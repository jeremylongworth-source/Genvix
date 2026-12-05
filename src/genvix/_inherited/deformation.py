"""Planar bending of a reference VTK mesh, retaining topology and UVs.

Units must be consistent: curvature is inverse world-coordinate length. The
local x axis points toward the bend centre, z runs along the undeformed strip,
and y is unchanged. This is geometry mapping, not a material solver.
"""
import math
import numpy as np
from vtk.util.numpy_support import vtk_to_numpy

class PlanarBendMesh:
    def __init__(self, mesh):
        self.mesh = mesh
        pd = mesh.GetPointData()
        self.points = vtk_to_numpy(mesh.GetPoints().GetData())
        self.normals = vtk_to_numpy(pd.GetNormals())
        self.tangents = vtk_to_numpy(pd.GetTangents())
        self.ref = self.points.astype(np.float64, copy=True)
        self.ref_normals = self.normals.astype(np.float64, copy=True)
        self.ref_tangents = self.tangents.astype(np.float64, copy=True)

    def update(self, strain, curvature):
        if not math.isfinite(strain) or not math.isfinite(curvature) or strain <= -1:
            raise ValueError('invalid bend parameters')
        x, y, z = self.ref.T
        a = z * (1.0 + strain)
        theta = curvature * a
        ca, sa = np.cos(theta), np.sin(theta)
        if abs(curvature) < 1e-12:
            self.points[:, 0] = x
            self.points[:, 2] = a
        else:
            if np.any(1.0-curvature*x <= 0):
                raise ValueError('nonpositive local arc radius')
            self.points[:, 0] = 2*np.sin(theta/2)**2/curvature + x*ca
            self.points[:, 2] = sa/curvature - x*sa
        self.points[:, 1] = y
        for dst, src in ((self.normals,self.ref_normals),(self.tangents,self.ref_tangents)):
            dst[:,0] = ca*src[:,0]+sa*src[:,2]
            dst[:,1] = src[:,1]
            dst[:,2] = -sa*src[:,0]+ca*src[:,2]
        self.mesh.GetPoints().GetData().Modified()
        self.mesh.GetPoints().Modified()
        self.mesh.GetPointData().GetNormals().Modified()
        self.mesh.GetPointData().GetTangents().Modified()
        self.mesh.Modified()
        return self.mesh
