def get_patches(arr, r):
    M = arr.shape[0]
    shape = (M - r + 1, M - r + 1, r, r)
    strides = arr.strides + arr.strides
    patches = np.lib.stride_tricks.as_strided(arr, shape=shape, strides=strides)
    patches = patches.reshape(-1, r, r)
    return patches
def NoiseEstim(image,patch_size):
    import math
    import statistics
    import numpy as np
    from numpy import linalg as LA
    X = get_patches(image,patch_size)
    s = (image.shape[0]-patch_size+1)*(image.shape[1]-patch_size+1)
    X = X.reshape(len(X), -1)  # shape: (num_patches, r*r)
    mu = np.mean(X, axis=0)    # shape: (r*r,)  
    
    
    # Covariance = np.zeros_like(X[0])
    # for i in range(len(X)):
    #     Covariance+= (X[i] - mu)*(X[i]-mu).T
    #     #print(Covariance)
    # Covariance *= 1/s
    diff = X - mu
    Covariance = (diff.T @ diff) / len(X)
    #print(Covariance)
    Eigenvalues = []
    #for i in Covariance:
    r = patch_size**2#len(Eigenvalues)
    Eigenvalues, eigenvectors = LA.eig(np.array(Covariance))
        #Eigenvalues.append(eigenvalues)
    sigma = -1
    #print(Eigenvalues)
    
    for i in range(1,r):
        EigenSum = sum(Eigenvalues[i:r])
        T = (1/(r-i+1)*EigenSum)
        #print(len(Eigenvalues[i:]),EigenSum,statistics.median(EigenSum),T)
        if T <= np.median(Eigenvalues[i:r]):
            sigma = math.sqrt(abs(T))
            break
    print(sigma,i)
    return sigma
