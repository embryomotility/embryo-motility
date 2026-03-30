"""
@name: motility.measure.py
@description:                  
    Functions for making motiliy measurements
@author: Christopher Brittin   
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date: 
"""
import numpy as np

def mean_background_change(Z,mask):
    Z0 = Z[:,mask == 0].astype(np.float32)
    D0 = abs(np.diff(Z0,axis=0))
    mu = D0.mean(axis=1)
    return mu

def pixel_change(Z,bkgrd):
    bkgrd = np.tile(bkgrd,(Z.shape[1],1)).T
    D = abs(np.diff(Z.astype(np.float32),axis=0))
    D = D / bkgrd
    return D

def pixel_change_loop(Z,bkgrd):
    """
    Tiling the bgrk in pixel_change is a time consuming step
    """
    bkgrd = np.tile(bkgrd,(Z.shape[1],1)).T
    D = abs(np.diff(Z.astype(np.float32),axis=0))
    for k in range(len(bkgrd)): D[k,:] = D[k,:] / bkgrd[k]
    return D
   
def proportion_pixel_change(D,mask,zthresh=2,num_baseline_frames=100):
    D1 = D[:,mask==1]
    
    mu = D1[:num_baseline_frames,:].mean()
    std = D1[:num_baseline_frames,:].std()
    
    D1 = np.divide(D1- mu,std)
    
    D1[D1<zthresh] = 0
    D1[D1>0] = 1
    
    p = D1.mean(axis=1)

    return p

def pixel_norm(Z,mask):
    ipos = Z[:,mask==1].mean(axis=1)
    ineg = Z[:,mask==0].mean(axis=1)
    istd = Z[:,mask==0].std(axis=1)
    return np.divide(ipos-ineg,istd)

