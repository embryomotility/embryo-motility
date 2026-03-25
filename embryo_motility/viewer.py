"""
@name: 
@description:                  

@author: Christopher Brittin   
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date: 
"""

import numpy as np


def first_image(I):
    img = I(0)

    # DISPLAY IMAGE
    import cv2
    while True:
        cv2.imshow('image', img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cv2.destroyAllWindows()


if __name__=="__main__":
    import argparse
    from embryo_motility.dstruct import DataPtr 
    from embryo_motility.imgstruct import NDTiff

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('data_dir',
                        action = 'store',
                        help = 'Function call')
    
    args = parser.parse_args()

    
    D = DataPtr(args.data_dir)
    I = NDTiff(D(0))
    
    print(I.A.shape)

    first_image(I)

    print('Smoke test passed!')




