"""Evaluate the original peak-radius graph without scanning every pair."""
from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def bounded_search(module):
    def components(chm, quadrants):
        y,x=np.nonzero(module._local_max_5x5(chm))
        if len(x)<module.MIN_PEAK_CLUSTER_SIZE:
            return None
        points=np.column_stack((y,x))
        # Unit pixel coordinates and an integer radius give the same inclusive
        # Euclidean edge predicate as the original squared-distance loop.
        edges=cKDTree(points).query_pairs(module.PEAK_CLUSTER_RADIUS,output_type='ndarray')
        matrix=coo_matrix((np.ones(len(edges),dtype=np.int8),(edges[:,0],edges[:,1])),shape=(len(x),len(x))).tocsr()
        _,labels=connected_components(matrix,directed=False)
        groups=defaultdict(list)
        for i,l in enumerate(labels):
            groups[l].append(i)
        # The legacy cluster dict was traversed in row-major first-member order.
        picked=sorted((g for g in groups.values() if len(g)>=module.MIN_PEAK_CLUSTER_SIZE),key=len,reverse=True)[:2]
        if not picked:
            return None
        best=picked[0]; runner=picked[1] if len(picked)>1 else None
        rows=y[best]; cols=x[best]
        q=int(np.argmax(np.bincount(quadrants[rows,cols],minlength=4)))
        coords=lambda idx:[(int(y[i]),int(x[i])) for i in idx]
        return q,len(best),len(runner or ()),(float(rows.mean()),float(cols.mean())),coords(best),coords(runner) if runner else None
    return components
