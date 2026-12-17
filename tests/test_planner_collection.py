import io
from contextlib import redirect_stdout
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

import numpy as np

from collect_planner import (Stop, execute_plan, features_for, frame_for, open_dataset,
                             reject_pending, teach_sequence)
from planner_core import JOINTS, POSES, Plan, make_plan, validate_poses, verify_layout


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.limits = np.array([[-2., 2.]]*6)
        self.poses = {name: np.zeros(6) for name in POSES}
        for i, name in enumerate(["pick_approach", "pick", "transfer", "place_approach", "place"]):
            self.poses[name][:5] = [0.1*i, -.05*i, .08*i, .1, -.02*i]
        self.poses["gripper_open"][-1] = .4
        self.poses["gripper_closed"][-1] = -.05
        self.velocity = np.array([.15]*6)
        self.acceleration = np.array([.09]*6)

    def plan(self, reverse=False):
        return make_plan(self.poses, np.zeros(6), self.limits, self.velocity,
                         self.acceleration, 20, reverse=reverse)

    def test_forward_reverse_limits_and_order(self):
        for reverse in [False, True]:
            plan = self.plan(reverse)
            np.testing.assert_array_equal(plan.actions[0], np.zeros(6))
            self.assertTrue(np.all(np.abs(np.diff(plan.actions, axis=0))*20 <= self.velocity+1e-8))
            self.assertTrue(np.all(np.abs(np.diff(plan.actions, n=2, axis=0))*400 <= self.acceleration+1e-8))
            idx = plan.stages.index("grasp_hold")
            expected = self.poses["place" if reverse else "pick"].copy()
            expected[-1] = -.05
            np.testing.assert_allclose(plan.actions[idx], expected)
            np.testing.assert_allclose(plan.actions[-1, :5], self.poses["home"][:5])
            self.assertAlmostEqual(plan.actions[-1, -1], .4)

    def test_unknown_profile_and_out_of_bounds_rejected(self):
        doc = {"profile_id": "a", "joint_names": JOINTS, "poses": {k: v.tolist() for k,v in self.poses.items()}}
        with self.assertRaises(ValueError):
            validate_poses(doc, "b", self.limits)
        self.poses["pick"][0] = 3
        with self.assertRaises(ValueError):
            self.plan()

    def test_stop_and_target_jump_prevent_commands(self):
        commands = []
        hardware = SimpleNamespace(state=lambda: np.zeros(6), snapshot=lambda execution: (np.zeros(6), {}, {}),
                                   command=lambda target: commands.append(target))
        spec = {"execution": {"max_tracking_error_rad": .15, "max_cycle_s": .2}}
        with tempfile.TemporaryDirectory() as folder:
            stop = Stop(Path(folder)/"STOP")
            stop.event.set()
            with self.assertRaises(InterruptedError):
                execute_plan(hardware, self.plan(), spec, stop, io.StringIO())
            self.assertEqual(commands, [])
            stop.event.clear()
            bad = Plan(np.ones((1,6)), ["bad_start"], 20, self.velocity)
            with self.assertRaises(ValueError):
                execute_plan(hardware, bad, spec, stop, io.StringIO())
            self.assertEqual(commands, [])


class TeachingSequenceTests(unittest.TestCase):
    class Hardware:
        def __init__(self):
            self.q=np.zeros(6)
        def __enter__(self): return self
        def __exit__(self,*args): return False
        def state(self): return self.q.copy()
        def snapshot(self,execution):
            return self.q.copy(),{'front':np.zeros((16,16,3),np.uint8),'wrist':np.zeros((16,16,3),np.uint8)},{}

    def test_enter_saves_each_pose_and_resume_preserves_existing(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);profile=folder/'profile.json';profile.write_text('{"profile_id":"test"}')
            path=folder/'poses.json';spec={'poses_path':str(path),'coordinate_profile':str(profile),'execution':{}}
            args=SimpleNamespace(overwrite=False,release=False)
            hardware=self.Hardware()
            with patch('collect_planner.Hardware',return_value=hardware),patch('collect_planner.time.sleep'),redirect_stdout(io.StringIO()):
                with patch('builtins.input',side_effect=['','','q']):
                    teach_sequence(args,spec,None,None,np.array([[-2.,2.]]*6))
                first=json.loads(path.read_text())
                self.assertEqual(list(first['poses']),POSES[:2])
                hardware.q[:]=.2
                with patch('builtins.input',side_effect=['']*6):
                    teach_sequence(args,spec,None,None,np.array([[-2.,2.]]*6))
                result=json.loads(path.read_text())
                self.assertEqual(list(result['poses']),POSES)
                self.assertEqual(result['poses']['home'],[0.]*6)
                self.assertEqual(result['poses']['gripper_closed'],[.2]*6)
                self.assertEqual(len(list((folder/'teaching_images').glob('*.png'))),16)
                # Once complete, the command must neither open hardware nor prompt.
                with patch('collect_planner.Hardware') as opening,patch('builtins.input') as prompt:
                    teach_sequence(args,spec,None,None,np.array([[-2.,2.]]*6))
                    opening.assert_not_called();prompt.assert_not_called()

    def test_unstable_pose_retries_same_step_before_saving(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);profile=folder/'profile.json';profile.write_text('{"profile_id":"test"}')
            path=folder/'poses.json'
            path.write_text(json.dumps({'profile_id':'test','joint_names':JOINTS,'poses':{n:[0.]*6 for n in POSES[:-1]}}))
            spec={'poses_path':str(path),'coordinate_profile':str(profile),'execution':{}}
            args=SimpleNamespace(overwrite=False,release=False)
            hardware=self.Hardware();hardware.q[:]=.2
            samples=[np.full(6,i*.01) for i in range(5)]+[np.full(6,.2)]*5
            with patch('collect_planner.Hardware',return_value=hardware),patch.object(hardware,'state',side_effect=samples),patch('collect_planner.time.sleep'),redirect_stdout(io.StringIO()) as output:
                with patch('builtins.input',side_effect=['','']) as prompt:
                    teach_sequence(args,spec,None,None,np.array([[-2.,2.]]*6))
                    self.assertEqual(prompt.call_count,2)
            self.assertIn('Поза не сохранена',output.getvalue())
            self.assertEqual(json.loads(path.read_text())['poses']['gripper_closed'],[.2]*6)


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.vision = {"source_roi": [5,5,20,20], "target_roi": [55,5,20,20],
                       "source_center": [15,15], "target_center": [65,15],
                       "blue_hsv": [[90,90,45],[140,255,255]], "min_blue_fraction": .04,
                       "max_empty_fraction": .01, "max_centroid_shift_px": 3}

    def test_transfer_direction_and_failed_reset(self):
        source = np.zeros((80,80,3), np.uint8)
        source[10:20,10:20] = [0,0,255]
        verify_layout(source, self.vision)
        with self.assertRaises(ValueError):
            verify_layout(source, self.vision, reverse=True)
        dest = np.zeros_like(source)
        dest[10:20,60:70] = [0,0,255]
        verify_layout(dest, self.vision, reverse=True)
        with self.assertRaises(ValueError):
            verify_layout(dest, self.vision)
        dest[10:20,10:20] = [0,0,255]
        with self.assertRaises(ValueError):
            verify_layout(dest, self.vision, reverse=True)


class DatasetTests(unittest.TestCase):
    def test_resume_after_first_attempt_rejected(self):
        app = SimpleNamespace(control_hz=20,cameras=[SimpleNamespace(name=n,height=64,width=64) for n in ['front','wrist']])
        frames={n:np.zeros((64,64,3),np.uint8) for n in ['front','wrist']}
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'dataset';profile=Path(folder)/'profile.json';profile.write_text('{}')
            spec={'dataset':{'root':str(root),'repo_id':'local/empty-auto-real-test'},'coordinate_profile':str(profile)}
            dataset=open_dataset(spec,app,{'test':'empty'},False)
            dataset.add_frame(frame_for(np.zeros(6),np.zeros(6),frames,'rejected'))
            reject_pending(dataset,Path(folder)/'rejected')
            dataset.finalize()
            dataset=open_dataset(spec,app,{'test':'empty'},True)
            dataset.finalize()
            self.assertEqual(json.loads((root/'meta/info.json').read_text())['total_episodes'],0)

    def test_video_dataset_resume_and_rejection(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        app = SimpleNamespace(control_hz=20, cameras=[SimpleNamespace(name=n,height=64,width=64) for n in ["front","wrist"]])
        frames = {"front": np.full((64,64,3), [20,30,220], dtype=np.uint8),
                  "wrist": np.full((64,64,3), [220,30,20], dtype=np.uint8)}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)/"dataset"
            profile = Path(folder)/"profile.json"
            profile.write_text('{}')
            spec = {"dataset": {"root":str(root), "repo_id":"local/auto-real-test"}, "coordinate_profile":str(profile)}
            contract = {"test": "same contract"}
            dataset = open_dataset(spec, app, contract, False)
            for i in range(4):
                dataset.add_frame(frame_for(np.full(6,i*.01),np.full(6,(i+1)*.01),frames,'test task',done=i==3))
            dataset.save_episode(parallel_encoding=False)
            for i in range(2):
                dataset.add_frame(frame_for(np.zeros(6),np.zeros(6),frames,'rejected'))
            reject_pending(dataset, Path(folder)/"rejected")
            self.assertFalse(dataset.has_pending_frames())
            self.assertEqual(len(list((Path(folder)/"rejected/rejected_images").rglob('*.png'))),4)
            dataset.finalize()
            info = json.loads((root/'meta/info.json').read_text())
            self.assertEqual(info['total_episodes'],1)
            self.assertEqual(info['total_frames'],4)
            dataset = open_dataset(spec, app, contract, True)
            for i in range(3):
                dataset.add_frame(frame_for(np.zeros(6),np.zeros(6),frames,'test task',done=i==2))
            dataset.save_episode(parallel_encoding=False)
            dataset.finalize()
            loaded = LeRobotDataset('local/auto-real-test',root=root)
            self.assertEqual(len(loaded),7)
            sample = loaded[0]
            self.assertEqual(tuple(sample['observation.images.front'].shape),(3,64,64))
            np.testing.assert_allclose(sample['action'].numpy(), np.full(6,.01), atol=1e-7)
            with self.assertRaises(ValueError):
                open_dataset(spec,app,{"test":"different"},True)


class TrainingPreparationTests(unittest.TestCase):
    def test_prepare_preserves_base_and_parses_installed_training_config(self):
        from collect_planner import configuration, write
        from planner_core import digest
        from train_auto_real import prepare
        from lerobot.configs import parser
        from lerobot.configs.train import TrainPipelineConfig
        import sys
        spec, app, mapping, limits, _, _ = configuration('configs/auto-real.yaml')
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder)
            spec['poses_path']=str(folder/'poses.json')
            spec['dataset']['root']=str(folder/'dataset')
            base=folder/'base';base.mkdir()
            policy={'type':'smolvla','vlm_model_name':'models/vlm','input_features':{
                'observation.state':{'type':'STATE','shape':[6]},
                'observation.images.camera1':{'type':'VISUAL','shape':[3,256,256]},
                'observation.images.camera2':{'type':'VISUAL','shape':[3,256,256]}},
                'output_features':{'action':{'type':'ACTION','shape':[6]}}}
            write(base/'config.json',policy)
            write(base/'policy_preprocessor.json',{'steps':[{'registry_name':'tokenizer_processor','config':{'tokenizer_name':'models/vlm'}}]})
            (base/'model.safetensors').write_bytes(b'weights are not loaded during preparation')
            poses={name:list(app.robot.home_pose) for name in POSES}
            poses['gripper_open'][-1]=.5;poses['gripper_closed'][-1]=-.08
            doc={'profile_id':json.loads(Path(spec['coordinate_profile']).read_text())['profile_id'],
                 'joint_names':JOINTS,'poses':poses}
            write(spec['poses_path'],doc)
            root=Path(spec['dataset']['root']);root.mkdir()
            write(root/'meta/info.json',{'total_episodes':1})
            write(root/'collection_contract.json',{'coordinate_profile_id':doc['profile_id'],
                  'teaching_sha256':digest(doc),'collection_sha256':digest(spec)})
            collection=folder/'collection.yaml';collection.write_text(yaml.safe_dump(spec))
            deploy=folder/'deploy.yaml';deploy.write_text(Path('configs/smolvla_auto-real.yaml').read_text())
            settings={'collection_config':str(collection),'base_checkpoint':str(base),
                      'init_checkpoint':str(folder/'init'),'output_dir':str(folder/'trained'),
                      'deployment_config':str(deploy),'steps':5,'batch_size':1,'num_workers':0,
                      'save_freq':5,'seed':42,'policy':{'optimizer_lr':1e-5,'n_action_steps':20}}
            argv,_,_=prepare(settings)
            self.assertEqual(json.loads((base/'config.json').read_text())['vlm_model_name'],'models/vlm')
            self.assertTrue((folder/'init/model.safetensors').is_symlink())
            new_deploy=yaml.safe_load(deploy.read_text())
            self.assertAlmostEqual(new_deploy['robot']['home_pose'][-1],.5)
            np.testing.assert_allclose(np.array(new_deploy['robot']['gripper_range'])*mapping.scale[-1]+mapping.offset[-1],[.5,-.08])
            @parser.wrap()
            def validate(cfg: TrainPipelineConfig):
                cfg.validate()
                return cfg
            with patch.object(sys,'argv',['validate',*argv[3:]]):
                parsed=validate()
            self.assertEqual(parsed.steps,5)
            self.assertEqual(parsed.policy.type,'smolvla')
            self.assertEqual(parsed.rename_map['observation.images.front'],'observation.images.camera1')


if __name__ == '__main__':
    unittest.main()
