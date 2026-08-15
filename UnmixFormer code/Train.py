import os
import time

import torch
import utils
import plots
import datasets
import pickle
import torch.nn as nn
import Reformer
import scipy.io as sio
import torchvision.transforms as T
from torchsummary import summary



class Transcoder(nn.Module):
    def __init__(self, P, L, size, hidden_c, patch, reduction):
        super(Transcoder, self).__init__()
        
        self.Reformer = Reformer.Restormer(bands = L, 
                                           end_mem = P,
                                           size = size,
                                           hidden_c = hidden_c,
                                           reduce = reduction,
                                           patch_size = patch,
                                           num_blocks = [2,4,6], 
                                           heads = [2,8,2],
                                           ffn_expansion_factor = 2,
                                           bias = False,
                                           LayerNorm_type = 'BiasFree')

    def forward(self, x):
        abd_map, recon = self.Reformer(x)
        return abd_map, recon


class NonZeroClipper(object):
    def __call__(self, module):
        if hasattr(module, 'weight'):
            w = module.weight.data
            w.clamp_(1e-6, 1)


class Train_test:
    def __init__(self, dataset, device, skip_train=False, save=False, **kwargs):
        super(Train_test, self).__init__()
        self.skip_train = skip_train
        self.device = device
        self.dataset = dataset
        self.save = save
        self.save_dir = "Restor_base_" + dataset + "_50/"
        os.makedirs(self.save_dir, exist_ok=True)
        if dataset == 'samson':
            self.P, self.L, self.col, self.size = 3, 156, 95, 95
            self.hc, self.patch, self.rdc = 128, 5, [144, 100]
            self.LR, self.EPOCH = 1e-3, 1000
            self.beta, self.gamma = 5e3, 5e-4
            self.weight_decay_param = 5e-4
            self.order_abd, self.order_endmem = (0, 1, 2), (0, 1, 2)
            self.data = datasets.Data(dataset, device=device)
            self.loader = self.data.get_loader(batch_size=self.col ** 2)
            self.init_weight = self.data.get("init_weight").unsqueeze(2).unsqueeze(3).float()
        elif dataset == 'apex':
            self.P, self.L, self.col, self.size = 4, 285, 110, 110
            self.hc, self.patch, self.rdc = 64, 5, [160, 100]
            self.LR, self.EPOCH = 1e-3, 1000
            self.beta, self.gamma = 5e3, 5e-2
            self.weight_decay_param = 4e-5
            self.order_abd, self.order_endmem = (0, 1, 2, 3), (0, 1, 2, 3)
            self.data = datasets.Data(dataset, device=device)
            self.loader = self.data.get_loader(batch_size=self.col ** 2)
            self.init_weight = self.data.get("init_weight").unsqueeze(2).unsqueeze(3).float()
        elif dataset == 'dc':
            self.P, self.L, self.col, self.size = 6, 191, 290, 290
            self.hc, self.patch, self.rdc = 128, 5, [128, 100]
            self.LR, self.EPOCH = 1e-3, 500
            self.beta, self.gamma = 5e3, 1e-3
            self.weight_decay_param = 1e-5
            self.order_abd, self.order_endmem = (0, 1, 2, 3, 4, 5), (0, 1, 2, 3, 4, 5)
            self.data = datasets.Data(dataset, device=device)
            self.loader = self.data.get_loader(batch_size=self.col ** 2)
            self.init_weight = self.data.get("init_weight").unsqueeze(2).unsqueeze(3).float()
        elif dataset == 'sim':
            self.P, self.L, self.col, self.size = 3, 200, 80, 80
            self.hc, self.patch, self.rdc = 32, 5, [128, 100]
            self.LR, self.EPOCH = 1e-3, 1000
            self.beta, self.gamma = 5e3, 5e-4
            self.weight_decay_param = 1e-5
            self.order_abd, self.order_endmem = (1, 2, 0), (1, 2, 0)
            # self.order_abd, self.order_endmem = (2, 1, 0), (2, 1, 0)
            self.data = datasets.Data(dataset, noise="50", device=device)
            self.loader = self.data.get_loader(batch_size=self.col ** 2)
            self.init_weight = self.data.get("init_weight").unsqueeze(2).unsqueeze(3).float()
        else:
            raise ValueError("Unknown dataset")

    def run(self):
        net = Transcoder(P=self.P, L=self.L, size=self.size, 
                         hidden_c=self.hc, patch=self.patch,
                         reduction=self.rdc).to(self.device)

        model_dict = net.state_dict()
        model_dict['Reformer.up4_1.body.weight'] = self.init_weight
        net.load_state_dict(model_dict)

        loss_func1 = nn.MSELoss(reduction='mean')
        loss_func2 = utils.SAD(self.L)
        optimizer = torch.optim.Adam(net.parameters(), lr=self.LR, weight_decay=self.weight_decay_param)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.8)
        apply_clamp_inst1 = NonZeroClipper()

        if not self.skip_train:
            time_start = time.time()
            net.train()
            for epoch in range(self.EPOCH):
                for i, x in enumerate(self.loader):

                    x = x.transpose(1, 0).view(1, -1, self.col, self.col)
                    abu_est, re_result = net(x)

                    loss_re = self.beta * loss_func1(re_result, x)
                    loss_sad = loss_func2(re_result.view(1, self.L, -1).transpose(1, 2),
                                          x.view(1, self.L, -1).transpose(1, 2))
                    loss_sad = self.gamma * torch.sum(loss_sad).float()

                    total_loss = loss_re + loss_sad

                    optimizer.zero_grad()
                    total_loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), max_norm=10, norm_type=1)
                    optimizer.step()

                    net.Reformer.up4_1.apply(apply_clamp_inst1)

                    if (epoch + 1) % 10 == 0:
                        print('Epoch:', (epoch+1), '| total loss: %.4f' % total_loss.data,
                              '| re loss: %.4f' % loss_re.data,
                              '| sad loss: %.4f' % loss_sad.data)

                scheduler.step()
            time_end = time.time()
            
            if self.save:
                with open(self.save_dir + 'weights.pickle', 'wb') as handle:
                    pickle.dump(net.state_dict(), handle)

            print(f'Total computational cost: {time_end - time_start:0.3f}')

        else:
            with open(self.save_dir + 'weights.pickle', 'rb') as handle:
                net.load_state_dict(pickle.load(handle))

        net.eval()
        x = self.data.get("hs_img").transpose(1, 0).view(1, -1, self.col, self.col)
        abu_est, re_result = net(x)
        abu_est = abu_est / (torch.sum(abu_est, dim=1))
        abu_est = abu_est.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
        target = torch.reshape(self.data.get("abd_map"), (self.col, self.col, self.P)).cpu().numpy()
        true_endmem = self.data.get("end_mem").numpy()
        est_endmem = net.state_dict()["Reformer.up4_1.body.weight"].cpu().numpy()
        est_endmem = est_endmem.reshape((self.L, self.P))

        abu_est = abu_est[:, :, self.order_abd]
        est_endmem = est_endmem[:, self.order_endmem]

        sio.savemat(self.save_dir + f"{self.dataset}_abd_map.mat", {"A_est": abu_est})
        sio.savemat(self.save_dir + f"{self.dataset}_endmem.mat", {"E_est": est_endmem, "E_gt": true_endmem})
        
        x = x.view(-1, self.col, self.col).permute(1, 2, 0).detach().cpu().numpy()
        re_result = re_result.view(-1, self.col, self.col).permute(1, 2, 0).detach().cpu().numpy()
        re = utils.compute_re(x, re_result)
        print("RE:", re)
        
        rmse_cls, mean_rmse = utils.compute_rmse(target, abu_est)
        print("Class-wise RMSE value:")
        for i in range(self.P):
            print("Class", i + 1, ":", rmse_cls[i])
        print("Mean RMSE:", mean_rmse)

        sad_cls, mean_sad = utils.compute_sad(est_endmem, true_endmem)
        print("Class-wise SAD value:")
        for i in range(self.P):
            print("Class", i + 1, ":", sad_cls[i])
        print("Mean SAD:", mean_sad)

        with open(self.save_dir + "results.txt", 'w') as file:
            file.write("SAD per class:\n")
            for i in range(self.P):
                file.write("Class {}: {:.4f}\n".format(i + 1, sad_cls[i]))
            file.write("Mean SAD: {:.4f}\n".format(mean_sad))
            file.write("RMSE per class:\n")
            for i in range(self.P):
                file.write("Class {}: {:.4f}\n".format(i + 1, rmse_cls[i]))
            file.write("Mean RMSE: {:.4f}\n".format(mean_rmse))
            file.write("RE: {:.4f}\n".format(re))

        plots.plot_abundance(target, abu_est, self.P, self.save_dir)
        plots.plot_endmembers(true_endmem, est_endmem, self.P, self.save_dir)
