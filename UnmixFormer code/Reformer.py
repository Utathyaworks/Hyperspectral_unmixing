import torch
import numbers
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange
from einops.layers.torch import Rearrange
from torchsummary import summary


##########################################################################
###############---------------Layer Norm-------------------###############
##########################################################################
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x,h,w):
    return rearrange(x, 'b (h w) c -> b c h w',h=h,w=w)

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma+1e-5) * self.weight

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type =='BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


##########################################################################
########---------Gated-Dconv Feed-Forward Network (GDFN)--------##########
##########################################################################
class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim*ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3,
                                stride=1, padding=1, groups=hidden_features*2, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


##########################################################################
#######-----Multi-DConv Head Transposed Self-Attention (MDTA)-----########
##########################################################################
class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim*3, dim*3, kernel_size=1, stride=1,
                                    padding=0, groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        


    def forward(self, x):
        b,c,h,w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q,k,v = qkv.chunk(3, dim=1)   
        
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)
        
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out



##########################################################################
################-------------Transformer---------------###################
##########################################################################
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(TransformerBlock, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))

        return x


##########################################################################
###--Image patch embedding with tokenization using Conv of patch size--###
##########################################################################
class PatchEmbedWithTokenization(nn.Module):
    def __init__(self, in_c, patch, size, hidden_c, verbose=False):
        super(PatchEmbedWithTokenization, self).__init__()
        
        self.verbose = verbose
        self.embed_dim = (patch**2) * in_c
        self.patch = patch
        # self.pos_embed = nn.Parameter(torch.rand((1, (size//patch)**2, in_c*(patch**2))))
        self.pos_embed = nn.Parameter(torch.rand((1, hidden_c, (size//patch)**2)))

        # self.proj = nn.Conv2d(in_c, self.embed_dim, kernel_size=patch, stride=patch, padding=0)
        
        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=patch, p2=patch),
        )
        
        self.token_wA = nn.Parameter(torch.empty(1, hidden_c, (size//patch)**2), requires_grad=True)
        torch.nn.init.xavier_normal_(self.token_wA)
        self.token_wV = nn.Parameter(torch.empty(1, (size//patch)**2, (size//patch)**2), requires_grad=True)
        torch.nn.init.xavier_normal_(self.token_wV)

    def forward(self, x):
        if self.verbose: print("x shape =", x.shape)
        x1 = self.to_patch_embedding(x)
        # x1 = x1 + self.pos_embed
        if self.verbose: print("x1 shape 0 =", x1.shape)
        x1 = x1.reshape(x.shape[0], self.embed_dim, -1)
        if self.verbose: print("x1 shape 1 =", x1.shape)
        wa = self.token_wA.expand(x1.shape[0],-1,-1)
        wa = rearrange(wa, 'b h w -> b w h')
        if self.verbose: print("wa shape = ", wa.shape)
        A = torch.einsum('bij,bjk->bik', x1, wa)
        if self.verbose: print("A shape = ", A.shape)
        A = rearrange(A, 'b h w -> b w h')
        if self.verbose: print("A shape rearrange = ", A.shape)
        A = A.softmax(dim=-1)
        wv = self.token_wV.expand(x1.shape[0],-1,-1)
        if self.verbose: print("wv shape = ", wv.shape)
        VV = torch.einsum('bij,bjk->bik', x1, wv)
        if self.verbose: print("VV shape = ", VV.shape)
        T = torch.einsum('bij,bjk->bik', A, VV)
        if self.verbose: print("T shape:", T.shape)
        T = T + self.pos_embed
        T = T.reshape(T.shape[0], T.shape[1], int(x1.shape[2]**0.5), int(x1.shape[2]**0.5))
        if self.verbose: print("Out shape:", T.shape)
        return T
    
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c, patch, bias=False):
        super(OverlapPatchEmbed, self).__init__()
        
        self.embed_dim = (patch**2) * in_c
        self.proj = nn.Conv2d(in_c, self.embed_dim, kernel_size=patch, stride=patch, padding=0, bias=bias)

    def forward(self, x):
        x = self.proj(x)
        return x


##########################################################################
#########----------------- Resizing modules ------------------############
##########################################################################
class Downsample(nn.Module):
    def __init__(self, in_feat, out_feat):
        super(Downsample, self).__init__()
        
        self.body = nn.Conv2d(in_feat, out_feat, kernel_size=3, stride=1, padding=1, bias=False)

    def forward(self, x):
        return self.body(x)

class Upsample(nn.Module):
    def __init__(self, in_feat, out_feat):
        super(Upsample, self).__init__()

        self.body = nn.Conv2d(in_feat, out_feat, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, x):
        return self.body(x)

##########################################################################
##############----------------- Restormer ------------------##############
##########################################################################
class Restormer(nn.Module):
    def __init__(self, bands = 150, end_mem = 3, size = 128, hidden_c = 128,
                 reduce = [128, 64], patch_size = 5, num_blocks = [2,4,6], 
                 heads = [1,2,4], ffn_expansion_factor = 3, bias = False,
                 LayerNorm_type = 'WithBias', verbose=False):
        super(Restormer, self).__init__()
        
        assert size % patch_size == 0, "Image size must be divisible by patch size"
        assert reduce[-1] % (patch_size**2) == 0, "Incompatible patch size / last reduce size"

        self.encoder_level1 = nn.Sequential(PatchEmbedWithTokenization(bands, size=size, hidden_c=hidden_c, patch=patch_size, verbose=verbose), *[TransformerBlock(dim=hidden_c, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])
        
        self.down1_2 = Downsample(hidden_c, reduce[0]) ## From Level 1 to Level 2
        self.encoder_level2 = nn.Sequential(*[TransformerBlock(dim=reduce[0], num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])
        
        self.down2_3 = Downsample(reduce[0], reduce[1]) ## From Level 2 to Level 3
        self.encoder_level3 = nn.Sequential(*[TransformerBlock(dim=reduce[1], num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])

        self.down3_4 = Downsample(reduce[1]//(patch_size**2), end_mem) ## From Level 3 to Level 4
        self.asc_anc = nn.Softmax(dim=1)

        self.up4_1 = Upsample(end_mem, bands) ## From Level 4 to Level 1
        
    def forward(self, img):

        out_enc_level1 = self.encoder_level1(img)
        
        out_enc_level1 = self.down1_2(out_enc_level1)
        out_enc_level2 = self.encoder_level2(out_enc_level1)

        out_enc_level2 = self.down2_3(out_enc_level2)
        out_enc_level3 = self.encoder_level3(out_enc_level2)
        
        latent = out_enc_level3.reshape(out_enc_level3.shape[0], -1, img.shape[2], img.shape[3])
        latent = self.down3_4(latent)
        latent = self.asc_anc(latent)
    
        out_dec = self.up4_1(latent)
        
        return latent, out_dec
    
##########################################################################
############----------------Independent Test-----------------#############
##########################################################################
if __name__ == "__main__":
    model = Restormer(bands = 200, 
                      end_mem = 3,
                      size = 80,
                      hidden_c = 32,
                      reduce = [128, 100],
                      patch_size = 5,
                      num_blocks = [2,4,6], 
                      heads = [2,8,2],
                      ffn_expansion_factor = 2,
                      bias = False,
                      LayerNorm_type = 'BiasFree',
                      verbose=True)
    summary(model, (200, 80, 80), depth=5)
    
    
    
    
    

