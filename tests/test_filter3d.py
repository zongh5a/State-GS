"""CPU contracts for optional filtering and PLY baking, without CUDA extensions."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from plyfile import PlyData, PlyElement

ROOT = Path(__file__).resolve().parents[1]
namespace = dict(torch=torch, nn=torch.nn, np=np, os=__import__('os'), math=math,
                 PlyData=PlyData, PlyElement=PlyElement, GSArgs=object, Scene=object,
                 raster=SimpleNamespace(Raster=lambda **kwargs: None),
                 base=SimpleNamespace(inverse_sigmoid=lambda x: torch.log(x / (1-x))))
tree = ast.parse((ROOT/'gs/gausplat.py').read_text())
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.ClassDef)], type_ignores=[]), 'gausplat', 'exec'), namespace)
GauSplat = namespace['GauSplat']


def camera():
    return SimpleNamespace(world_view_transform=torch.eye(4), img_width=100,
                           img_height=100, FovX=math.pi/2, FovY=math.pi/2)


def model(enabled):
    m = GauSplat.__new__(GauSplat)
    torch.nn.Module.__init__(m)
    m.args = SimpleNamespace(use_filter3d=enabled)
    m.scene = SimpleNamespace(train_cameras=[camera()])
    m.filter_3d_baked = False
    m.register_buffer('filter_3d', None, persistent=False)
    m.act_scaling, m.deact_scaling = torch.exp, torch.log
    m.act_opacity = torch.sigmoid
    m.deact_opacity = namespace['base'].inverse_sigmoid
    m.act_rotation = torch.nn.functional.normalize
    for name,value in dict(_xyz=[[0.,0.,2.],[0.,0.,4.],[20.,0.,2.]],
                           _scaling=[[-2.,-3.,-4.]]*3, _opacity=[[.3]]*3,
                           _rotation=[[1.,0.,0.,0.]]*3).items():
        setattr(m,name,torch.nn.Parameter(torch.tensor(value)))
    m._col_dc = torch.nn.Parameter(torch.zeros(3,1,3))
    m._col_rest = torch.nn.Parameter(torch.zeros(3,15,3))
    m.compute_3d_filter()
    return m


class FilterTests(unittest.TestCase):
    def test_default_disabled_and_legacy_snapshot(self):
        tree = ast.parse((ROOT/'args/gs.py').read_text())
        flag = [n.value.value for n in ast.walk(tree) if isinstance(n,ast.Assign)
                and any(isinstance(t,ast.Attribute) and t.attr=='use_filter3d' for t in n.targets)]
        self.assertEqual(flag,[False])
        m=model(False);self.assertIsNone(m.filter_3d)
        active=m.get_active_paras()
        self.assertTrue(torch.equal(active[4],m._scaling.exp()))
        self.assertTrue(torch.equal(active[5],m._opacity.sigmoid()))
        data=m.save_gaussian_model(3);self.assertEqual(len(data),7)
        np.testing.assert_array_equal(data[5],m._opacity.detach().numpy())

    def test_radius_compensation_and_gradients(self):
        m=model(True)
        expected=torch.tensor([2.,4.,4.])[:,None]/50*math.sqrt(.2)
        torch.testing.assert_close(m.filter_3d,expected)
        active=m.get_active_paras();s=m._scaling.exp();f2=s.square()+expected.square()
        torch.testing.assert_close(active[4],f2.sqrt())
        torch.testing.assert_close(active[5],m._opacity.sigmoid()*torch.sqrt(s.square().prod(1)/f2.prod(1))[:,None])
        (active[4].sum()+active[5].sum()).backward()
        self.assertTrue(torch.isfinite(m._scaling.grad).all())
        self.assertTrue(torch.isfinite(m._opacity.grad).all())
        m._xyz=torch.nn.Parameter(m._xyz[:2].detach());m.compute_3d_filter()
        self.assertEqual(m.filter_3d.shape,(2,1))

    def test_render_coordinates_and_scaled_cameras(self):
        m=model(True)
        c=camera();c.img_width=c.img_height=50
        m.scene.train_cameras=[c];m.compute_3d_filter()
        torch.testing.assert_close(m.filter_3d,torch.tensor([2.,4.,4.])[:,None]/25*math.sqrt(.2))
        # World-to-camera translation, not the unnormalized COLMAP pose.
        c.world_view_transform=torch.eye(4);c.world_view_transform[3,2]=1.
        m.compute_3d_filter()
        torch.testing.assert_close(m.filter_3d,torch.tensor([3.,5.,5.])[:,None]/25*math.sqrt(.2))

    def test_bake_reload_and_resave(self):
        original_tensor=torch.tensor
        def cpu_tensor(*args,**kwargs):
            if kwargs.get('device')=='cuda':kwargs['device']='cpu'
            return original_tensor(*args,**kwargs)
        for enabled in (False,True):
            m=model(enabled);before={n:p.detach().clone() for n,p in m.named_parameters()}
            active=m.get_active_paras();data=m.save_gaussian_model(3)
            with tempfile.TemporaryDirectory(dir=ROOT) as folder:
                m.save_gaussian_model(None,folder,data)
                path=Path(folder)/'point_cloud/iteration_3/point_cloud.ply'
                ply=PlyData.read(path, mmap=False)
                self.assertEqual('filter_3d_baked=1' in ply.comments,enabled)
                for switch in (False,True):
                    with patch.object(torch,'tensor',cpu_tensor):
                        loaded=GauSplat(SimpleNamespace(use_filter3d=switch,gs_ply=str(path),white_background=False),m.scene)
                    self.assertEqual(loaded.filter_3d_baked,enabled)
                    if enabled or not switch:
                        torch.testing.assert_close(loaded.get_active_paras()[4],active[4],rtol=1e-5,atol=1e-7)
                        torch.testing.assert_close(loaded.get_active_paras()[5],active[5],rtol=1e-5,atol=1e-7)
                        self.assertIsNone(loaded.filter_3d)
                    else:self.assertIsNotNone(loaded.filter_3d)
                    saved=loaded.save_gaussian_model(4)
                    self.assertEqual(len(saved)==8,enabled or switch)
            for name,p in m.named_parameters():self.assertTrue(torch.equal(p,before[name]))

    def test_empty_visibility_and_refresh_hook(self):
        m=model(True);m.scene.train_cameras=[]
        with self.assertRaisesRegex(ValueError,'visible'):m.compute_3d_filter()
        t=ast.parse((ROOT/'gs/training.py').read_text())
        update=next(n for n in ast.walk(t) if isinstance(n,ast.FunctionDef) and n.name=='update_state')
        self.assertTrue(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                            and n.func.attr=='compute_3d_filter' for n in ast.walk(update)))


if __name__=='__main__':unittest.main()
