"""
@name: embryo_motility.imgstruct.py
@description:                  
Classes for handling image structures

@author: Christopher Brittin   
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date: 
"""
import io
import contextlib
import numpy as np

from ndstorage import Dataset

def array_16bit_to_8bit(a,display_min=None,display_max=None):
    # If already 8bit, return array
    if a.dtype == 'uint8': return a
    a = np.array(a,copy=True)
    if display_min is None: display_min = np.amin(a)
    if display_max is None: display_max = np.amax(a)
    a.clip(display_min, display_max, out=a)
    a -= display_min
    np.floor_divide(a, (display_max - display_min + 1) / 256,
                    out=a, casting='unsafe')
    return a.astype('uint8') 



class NDTiff():
    def __init__(self,image_path,**kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            self.A = Dataset(image_path).as_array()
            if len(self.A.shape) == 4 and self.A.shape[0] == 1:
                self.A = da.squeeze(self.A,axis=0)
            elif len(self.A.shape) == 6:
                self.A = da.squeeze(self.A,axis=(0,2,3))

    def __getitem__(self,idx):
        return np.array(self.A[idx,:,:])
    
    def __call__(self,idx):
        return array_16bit_to_8bit(self[idx])
    
    def sequence_size(self):
        return self.A.shape[0]

    def get_stack_size(self):
        return 1

    def shape(self):
        return (self.A.shape[1],self.A.shape[2])

    def pxmin(self):
        return int(self.A[0,:,:].min())

    def pxmax(self):
        return int(self.A[0,:,:].max())




if __name__=="__main__":
    import argparse
    from embryo_motility.dstruct import DataPtr 

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('data_dir',
                        action = 'store',
                        help = 'Function call')
    
    args = parser.parse_args()

    
    D = DataPtr(args.data_dir)
    I = NDTiff(D(0))

    print(f'Image shape {I.shape()}')

    print('Smoke test passed!')



