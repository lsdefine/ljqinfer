from .gemm import Matmul

class WoB(Matmul):
    dims = (1024,5120)
    def __init__(self,x,weight,out,tiling):
        if (x.shape[-1],weight.shape[0]) != self.dims: raise ValueError('projection geometry')
        super().__init__(x,weight,out)
        self.tiling=tiling
class DraftVocab(WoB): dims=(5120,16160)
class MarkovHead(WoB): dims=(256,16160)
class DraftSharedDown(WoB): dims=(288,5120)
