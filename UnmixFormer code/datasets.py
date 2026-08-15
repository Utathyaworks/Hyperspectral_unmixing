import torch.utils.data
import scipy.io as sio


class TrainData(torch.utils.data.Dataset):
    def __init__(self, img, target, transform=None):
        self.img = img.float()
        self.target = target.float()
        self.transform = transform

    def __getitem__(self, index):
        img = self.img[index]
        if self.transform:
            img = self.transform(img)
        return img

    def __len__(self):
        return len(self.img)


class Data:
    def __init__(self, dataset, noise="00", device="cpu"):
        super(Data, self).__init__()

        data_path = "./data/" + dataset + "_dataset.mat"
        if dataset == 'samson':
            self.P, self.L, self.col = 3, 156, 95
        elif dataset == 'apex':
            self.P, self.L, self.col = 4, 258, 110
        elif dataset == 'dc':
            self.P, self.L, self.col = 6, 191, 290
        elif dataset == 'sim':
            self.P, self.L, self.col = 3, 200, 80

        data = sio.loadmat(data_path)
        if dataset == "sim":
            self.A = torch.from_numpy(data['A'].T).to(device)
            self.M = torch.from_numpy(data['M'])
            if noise == "50":
                self.Y = torch.from_numpy(data['Y_50'].T).to(device)
                self.M1 = torch.from_numpy(data['M1_50'])
            elif noise == "40":
                self.Y = torch.from_numpy(data['Y_40'].T).to(device)
                self.M1 = torch.from_numpy(data['M1_40'])
            elif noise == "30":
                self.Y = torch.from_numpy(data['Y_30'].T).to(device)
                self.M1 = torch.from_numpy(data['M1_30'])
            elif noise == "20":
                self.Y = torch.from_numpy(data['Y_20'].T).to(device)
                self.M1 = torch.from_numpy(data['M1_20'])
            else:
                self.Y = torch.from_numpy(data['Y'].T).to(device)
                self.M1 = torch.from_numpy(data['M1'])
        else:
            self.Y = torch.from_numpy(data['Y'].T).to(device)
            self.A = torch.from_numpy(data['A'].T).to(device)
            self.M = torch.from_numpy(data['M'])
            self.M1 = torch.from_numpy(data['M1'])

    def get(self, typ):
        if typ == "hs_img":
            return self.Y.float()
        elif typ == "abd_map":
            return self.A.float()
        elif typ == "end_mem":
            return self.M
        elif typ == "init_weight":
            return self.M1

    def get_loader(self, batch_size=1):
        train_dataset = TrainData(img=self.Y, target=self.A, transform=None)
        train_loader = torch.utils.data.DataLoader(dataset=train_dataset,
                                                   batch_size=batch_size,
                                                   shuffle=False)
        return train_loader
