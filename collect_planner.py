"""Teach a real SO-101 route, preview it, then record verified planner episodes."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import logging
from pathlib import Path
import shutil
import signal
import threading
import time
import uuid

import cv2
import numpy as np
import yaml

from joint_coordinates import JointCoordinates
from planner_core import JOINTS, POSES, digest, make_plan, validate_poses, vector, verify_layout, roi_detection

VIDEO_ENCODER = {"vcodec": "h264", "pix_fmt": "yuv420p", "g": 20, "crf": 18, "preset": "fast"}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def configuration(path):
    from control_robot import parse_config
    spec = yaml.safe_load(Path(path).read_text())
    hardware = yaml.safe_load(Path(spec["hardware_config"]).read_text())
    hardware["robot"]["coordinate_profile"] = spec["coordinate_profile"]
    # Store real RGB camera samples, with no training normalization baked in.
    hardware["camera_preprocess"]["preserve_aspect"] = True
    hardware["camera_preprocess"]["target_value_range"] = "uint8_0_255"
    hardware["camera_preprocess"]["target_color_order"] = "RGB"
    app = parse_config(hardware)
    if {c.name for c in app.cameras} != {"front", "wrist"}:
        raise ValueError("Exactly front and wrist cameras are required")
    if any(c.fps != app.control_hz for c in app.cameras):
        raise ValueError("Both cameras and collection must use the same FPS")
    mapping = JointCoordinates(spec["coordinate_profile"], JOINTS)
    profile = read(spec["coordinate_profile"])
    tick = 2*np.pi/4095
    raw_limits = np.array([[profile["follower_calibration"][n]["range_min"],
                            profile["follower_calibration"][n]["range_max"]] for n in JOINTS])
    limits = (raw_limits - 2048) * tick
    app_limits = np.asarray(app.robot.joint_limits, float)
    limits[:, 0] = np.maximum(limits[:, 0], app_limits[:, 0])
    limits[:, 1] = np.minimum(limits[:, 1], app_limits[:, 1])
    speed = float(spec["planner"]["speed_scale"])
    if not np.isfinite(speed) or not 0 < speed <= 1:
        raise ValueError("planner.speed_scale must be in (0,1]")
    gripper_speed = float(spec["planner"].get("gripper_speed_scale", speed))
    if not np.isfinite(gripper_speed) or not 0 < gripper_speed <= 1:
        raise ValueError("planner.gripper_speed_scale must be in (0,1]")
    velocity = vector(app.robot.max_joint_velocity, "max_joint_velocity").copy()
    acceleration = vector(spec["planner"]["max_joint_acceleration"], "max_joint_acceleration").copy()
    velocity[-1] *= abs(mapping.scale[-1])
    acceleration[-1] *= abs(mapping.scale[-1])
    scales = np.asarray([speed]*5 + [gripper_speed])
    velocity *= scales
    acceleration *= scales
    if np.any(velocity <= 0) or np.any(acceleration <= 0):
        raise ValueError("Positive motion limits required")
    for key in ("max_tracking_error_rad", "max_frame_age_s", "max_camera_skew_s", "max_cycle_s", "home_tolerance_rad"):
        if not np.isfinite(spec["execution"][key]) or spec["execution"][key] <= 0:
            raise ValueError(f"execution.{key} must be finite and positive")
    vision = spec["vision"]
    if not isinstance(vision["verification_frames"], int) or vision["verification_frames"] < 2:
        raise ValueError("Verify object placement using at least two fresh frames")
    if not 0 <= vision["max_empty_fraction"] < vision["min_blue_fraction"] <= 1:
        raise ValueError("Vision fractions must satisfy 0 <= empty < present <= 1")
    if not np.isfinite(vision["max_centroid_shift_px"]) or vision["max_centroid_shift_px"] <= 0:
        raise ValueError("Positive finite centroid tolerance required")
    target_tolerance = vision.get("target_max_centroid_shift_px", vision["max_centroid_shift_px"])
    if not np.isfinite(target_tolerance) or target_tolerance <= 0:
        raise ValueError("Positive finite target centroid tolerance required")
    return spec, app, mapping, limits, velocity, acceleration


class Hardware:
    """Read-only connections by default; collection explicitly releases on exit."""
    def __init__(self, app, mapping, *, release_on_exit=False):
        self.app, self.mapping = app, mapping
        self.release_on_exit = release_on_exit
        self.robot = None
        self.cameras = None
        self.armed = False
        self._hold_on_exit = False
        self._released = False

    def __enter__(self):
        from control_robot import RobotController, CameraManager
        from lerobot.robots.so_follower.so_follower import SO101Follower
        from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
        self.lock = open(f"/tmp/so101_planner_{Path(self.app.robot.port).name}.lock", "a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.controller = RobotController(self.app, JOINTS)
            self.robot = SO101Follower(SO101FollowerConfig(
                port=self.app.robot.port, id=self.app.robot.id, cameras={}, use_degrees=True,
                calibration_dir=Path(self.app.robot.calibration_dir) if self.app.robot.calibration_dir else None))
            self.mapping.validate_calibration(self.robot.calibration)
            self.controller.robot = self.robot
            self.robot.bus.connect()
            if not self.robot.bus.is_calibrated:
                raise ValueError("Motor calibration changed; refusing automatic recalibration")
            self.cameras = CameraManager(self.app)
            self.cameras.connect()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def state(self):
        obs = self.controller.get_observation()
        return vector([obs[n + ".pos"] for n in JOINTS])

    def snapshot(self, execution):
        q = self.state()
        frames, times = {}, {}
        for name, camera in self.cameras.cameras.items():
            with camera.frame_lock:
                frame, timestamp = camera.latest_frame, camera.latest_timestamp
                if frame is None or timestamp is None:
                    raise ValueError(f"No frame from {name}")
                frame = frame.copy()
            age = time.perf_counter() - timestamp
            if age < 0 or age > execution["max_frame_age_s"]:
                raise TimeoutError(f"Stale camera {name}: {age:.3f}s")
            frames[name] = self.cameras.preprocessors[name].preprocess(frame)
            times[name] = float(timestamp)
        if max(times.values()) - min(times.values()) > execution["max_camera_skew_s"]:
            raise TimeoutError("Camera timestamps are too far apart")
        return q, frames, times

    def arm(self):
        self._released = False
        # Reject other operating modes instead of reconfiguring the arm.
        for name in JOINTS:
            mode = self.robot.bus.read("Operating_Mode", name, normalize=False)
            expected = self.robot.bus._definition(name).operating_modes["position"]
            if mode != expected:
                raise ValueError(f"{name} is not in position mode")
        self.controller.send_action(self.state())
        # A failed acknowledgement can leave some motors enabled. Keep the
        # current-pose hold available during cleanup even if arming fails.
        self._hold_on_exit = True
        bus = self.robot.bus
        for name in JOINTS:
            if bus.read("Torque_Enable", name, normalize=False, num_retry=2) == 1:
                continue
            try:
                bus.enable_torque(motors=name, num_retry=2)
            except ConnectionError:
                # The write may have succeeded while its response was lost.
                # Only a successful readback permits arming to continue.
                if bus.read("Torque_Enable", name, normalize=False, num_retry=2) != 1:
                    raise
                logging.warning("Torque enable acknowledgement lost for %s; readback confirms enabled", name)
        for name in JOINTS:
            if bus.read("Torque_Enable", name, normalize=False, num_retry=2) != 1:
                raise ConnectionError(f"Torque enable verification failed for {name}; collection aborted")
        self.armed = True

    def command(self, target):
        if not self.armed:
            raise RuntimeError("Hardware motion has not been armed")
        returned = self.controller.send_action(target)
        # Record the goal after driver clipping and integer encoder quantization.
        native = {n: returned[n + ".pos"] for n in JOINTS}
        ticks = self.robot.bus._unnormalize({self.robot.bus.motors[n].id: native[n] for n in JOINTS})
        normalized = self.robot.bus._normalize(ticks)
        sent = self.mapping.to_policy([normalized[self.robot.bus.motors[n].id] for n in JOINTS])
        return sent, returned

    def hold(self):
        if self.armed or self._hold_on_exit:
            self.controller.send_action(self.state())

    def release(self):
        """Disable all motors and confirm the result without sending position goals."""
        if self._released:
            return
        self.armed = False
        self._hold_on_exit = False
        bus = self.robot.bus
        acknowledgement_error = None
        try:
            bus.disable_torque(num_retry=2)
        except ConnectionError as error:
            acknowledgement_error = error
        failures = {}
        for name in JOINTS:
            try:
                value = bus.read("Torque_Enable", name, normalize=False, num_retry=2)
                if value != 0:
                    failures[name] = f"Torque_Enable={value}"
            except Exception as error:
                failures[name] = str(error)
        if failures:
            raise ConnectionError(f"Could not confirm all motors released: {failures}") from acknowledgement_error
        if acknowledgement_error:
            logging.warning("Torque release acknowledgement lost; readback confirms all motors disabled")
        self._released = True
        print("Все моторы освобождены: Torque_Enable=0. Поддерживайте руку.", flush=True)

    def __exit__(self, *exc):
        try:
            if self.robot and self.robot.bus.is_connected:
                try:
                    try:
                        if self.release_on_exit:
                            self.release()
                        else:
                            self.hold()
                    except Exception:
                        logging.exception("Could not %s arm during cleanup",
                                          "release" if self.release_on_exit else "hold")
                        if not exc or exc[0] is None:
                            raise
                finally:
                    self.robot.bus.disconnect(disable_torque=False)
        finally:
            try:
                if self.cameras:
                    self.cameras.disconnect()
            finally:
                self.lock.close()


class Stop:
    def __init__(self, path):
        self.path = Path(path)
        self.event = threading.Event()
        self.listener = None
        self.old = {}

    def check(self):
        if self.event.is_set() or self.path.exists():
            raise InterruptedError("Collection stopped: space, Ctrl+C, signal or STOP file")

    def __enter__(self):
        from pynput import keyboard
        self.check()
        self.listener = keyboard.Listener(on_press=lambda key: self.event.set() if key == keyboard.Key.space else None)
        self.listener.start()
        self.listener.wait()
        for sig in (signal.SIGINT, signal.SIGTERM):
            self.old[sig] = signal.signal(sig, lambda *args: self.event.set())
        return self

    def __exit__(self, *exc):
        if self.listener:
            self.listener.stop()
        for sig, handler in self.old.items():
            signal.signal(sig, handler)


def poses_for(spec, mapping, limits):
    document = read(spec["poses_path"])
    return document, validate_poses(document, read(spec["coordinate_profile"])["profile_id"], limits)


def plan_for(spec, app, poses, start, limits, velocity, acceleration, reverse=False):
    return make_plan(poses, start, limits, velocity, acceleration, app.control_hz,
                     reverse=reverse, min_segment_s=spec["planner"]["min_segment_s"],
                     grip_hold_s=spec["planner"]["grip_hold_s"], settle_s=spec["planner"]["settle_s"],
                     place_wrist_offset_deg=float(spec["planner"].get("place_wrist_offset_deg", 0.0)))


def features_for(app):
    features = {"observation.state": {"dtype": "float32", "shape": (6,), "names": JOINTS},
                "action": {"dtype": "float32", "shape": (6,), "names": JOINTS},
                "next.done": {"dtype": "bool", "shape": (1,), "names": None}}
    for c in app.cameras:
        features[f"observation.images.{c.name}"] = {"dtype": "video", "shape": (c.height, c.width, 3),
                                                      "names": ["height", "width", "channels"]}
    return features


def open_dataset(spec, app, contract, resume):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.configs.video import RGBEncoderConfig
    encoder = RGBEncoderConfig(**VIDEO_ENCODER)
    root = Path(spec["dataset"]["root"])
    if root.exists():
        if not resume:
            raise ValueError("Dataset exists; use --resume or choose a new dataset.root")
        previous = read(root / "collection_contract.json")
        if previous != contract:
            changed = sorted(k for k in set(previous) | set(contract) if previous.get(k) != contract.get(k))
            info = read(root / "meta" / "info.json")
            if info.get("total_episodes") == 0 and info.get("total_frames") == 0:
                # Preserve everything, including any interrupted attempt's files.
                # There are no accepted examples to mix with the new contract.
                archive = Path("outputs/auto-real_collection/dataset_backups") / (
                    root.name + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8])
                archive.parent.mkdir(parents=True, exist_ok=True)
                root.rename(archive)
                logging.warning("Empty dataset contract changed (%s); archived at %s; creating a fresh dataset",
                                ", ".join(changed), archive)
                return open_dataset(spec, app, contract, resume=False)
            raise ValueError(
                f"Dataset contract differs ({', '.join(changed)}). The dataset contains recorded frames; "
                "choose a new dataset.root to preserve its collection settings. "
                "collection_sha256 covers the entire collection config, including vision regions and centers."
            )
        dataset = LeRobotDataset.resume(spec["dataset"]["repo_id"], root=root, image_writer_threads=4,
                                       rgb_encoder=encoder, encoder_threads=2)
    else:
        dataset = LeRobotDataset.create(spec["dataset"]["repo_id"], fps=app.control_hz,
                    features=features_for(app), root=root, robot_type="so101_follower", image_writer_threads=4,
                    rgb_encoder=encoder, encoder_threads=2)
        write(root / "collection_contract.json", contract)
        (root / "collection_config.yaml").write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True))
        write(root / "taught_poses.json", read(spec["poses_path"]))
        shutil.copy2(spec["coordinate_profile"], root / "so101_real_coordinate_profile.json")
    return dataset


def frame_for(q, action, frames, task, done=False):
    return {"observation.state": q.astype(np.float32), "action": action.astype(np.float32),
            "next.done": np.asarray([done], dtype=bool), "task": task,
            **{f"observation.images.{name}": frame for name, frame in frames.items()}}


def reject_pending(dataset, folder):
    """Preserve failed images separately and remove their training buffer."""
    if not dataset.has_pending_frames():
        return
    writer = dataset.writer
    writer._wait_image_writer()
    index = writer._get_episode_buffer_index()
    for name in dataset.meta.camera_keys:
        source = writer._get_image_file_dir(index, name)
        if source.exists():
            target = folder / "rejected_images" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(target))
    dataset.clear_episode_buffer(delete_images=False)


def execute_plan(hardware, plan, spec, stop, audit, dataset=None):
    dt = 1 / plan.fps
    previous = hardware.state()
    deadline = time.perf_counter()
    for index, (target, stage) in enumerate(zip(plan.actions, plan.stages)):
        stop.check()
        started = time.perf_counter()
        q, frames, stamps = hardware.snapshot(spec["execution"])
        after_snapshot = time.perf_counter()
        timings = {"snapshot": after_snapshot-started}
        if timings["snapshot"] > spec["execution"]["max_cycle_s"]:
            raise TimeoutError(
                f"Snapshot took {timings['snapshot']:.3f}s; refusing command at index {index} ({stage})")
        if np.max(np.abs(q[:5]-previous[:5])) > spec["execution"]["max_tracking_error_rad"]:
            raise ValueError("Arm tracking error exceeded threshold; stopped before next command")
        # Account for one encoder tick in each adjacent rounded goal. Reject stale
        # starts and large jumps before writing any new trajectory target.
        if np.any(np.abs(target-previous) > plan.velocity/plan.fps + 4*np.pi/4095 + 1e-8):
            raise ValueError("Next target exceeds per-cycle velocity bound")
        stop.check()
        if time.perf_counter()-started > spec["execution"]["max_cycle_s"]:
            raise TimeoutError(f"Pre-command checks exceeded cycle budget at index {index} ({stage})")
        sent, native = hardware.command(target)
        after_command = time.perf_counter()
        timings["command"] = after_command-after_snapshot
        if dataset is not None:
            dataset.add_frame(frame_for(q, sent, frames, spec["task"]))
        after_record = time.perf_counter()
        timings["add_frame"] = after_record-after_command
        audit.write(json.dumps({"index": index, "stage": stage, "monotonic_s": started,
                    "camera_receive_s": stamps, "state": q.tolist(), "planned_target": target.tolist(),
                    "sent_target": sent.tolist(), "returned_driver_target": native,
                    "timings_s": timings}, allow_nan=False)+"\n")
        if index % 20 == 0:
            audit.flush()
        previous = sent
        elapsed = time.perf_counter()-started
        timings["audit"] = time.perf_counter()-after_record
        if elapsed > spec["execution"]["max_cycle_s"]:
            raise TimeoutError(
                f"Control cycle took {elapsed:.3f}s at index {index} ({stage}); "
                f"timings_s={timings}; refusing next command")
        deadline += dt
        if deadline < time.perf_counter():
            deadline = time.perf_counter()  # Never accelerate to catch up with missed deadlines.
        stop.event.wait(max(0, deadline-time.perf_counter()))
    stop.check()
    hardware.hold()


def stable_layout(hardware, spec, stop=None, reverse=False):
    results = []
    for _ in range(spec["vision"]["verification_frames"]):
        if stop:
            stop.check()
        _, frames, _ = hardware.snapshot(spec["execution"])
        try:
            results.append(verify_layout(frames["front"], spec["vision"], reverse=reverse))
        except ValueError as error:
            output = Path(spec["audit_dir"]) / "vision_failure"
            output.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output / "front.png"), cv2.cvtColor(frames["front"], cv2.COLOR_RGB2BGR))
            write(output / "result.json", {"error": str(error), "reverse": reverse,
                                          "vision": spec["vision"]})
            raise
        time.sleep(1/hardware.app.control_hz)
    return results[-1]


def collect(args, spec, app, mapping, limits, velocity, acceleration):
    document, poses = poses_for(spec, mapping, limits)
    if not args.execute:
        preview(spec, app, mapping, limits, velocity, acceleration)
        print("Preview only. To record robot movements add --execute.")
        return
    count = spec["dataset"]["episodes"] if args.episodes is None else args.episodes
    if not isinstance(count, int) or count <= 0:
        raise ValueError("Positive episode count required")
    contract = {"schema": "so101_planner_collection_v1", "fps": app.control_hz,
                "coordinate_profile_id": read(spec["coordinate_profile"])["profile_id"],
                "teaching_sha256": digest(document), "collection_sha256": digest(spec),
                "video_encoder": VIDEO_ENCODER,
                "joint_names": JOINTS, "units": ["rad"]*6,
                "action": "absolute sent joint target after driver quantization",
                "timing": "state and RGB images before the paired action",
                "cameras": {c.name: [c.height, c.width, 3] for c in app.cameras}}
    print(f"Will collect {count} forward episodes and return the cube along the reverse route.")
    print("After each transfer/reset cycle and on exit, torque is disabled: support the arm.")
    print("Space / Ctrl+C / STOP file stops execution and releases motors during cleanup.")
    if input("Type COLLECT to start real robot motions: ").strip() != "COLLECT":
        raise RuntimeError("Collection cancelled")
    dataset = None
    with Stop(spec["execution"]["stop_file"]) as stop, Hardware(app, mapping, release_on_exit=True) as hardware:
        try:
            for attempt in range(count):
                stop.check()
                q = hardware.state()
                if np.max(np.abs(q[:5]-poses["home"][:5])) > spec["execution"]["home_tolerance_rad"]:
                    raise ValueError("Arm must be at the taught home before collection")
                stable_layout(hardware, spec, stop)
                plan = plan_for(spec, app, poses, q, limits, velocity, acceleration)
                # Validate the reset route before the first physical command.
                reset = plan_for(spec, app, poses, plan.actions[-1], limits, velocity, acceleration, True)
                if dataset is None:
                    dataset = open_dataset(spec, app, contract, args.resume)
                folder = Path(spec["audit_dir"]) / (datetime.now().strftime("%Y%m%d_%H%M%S_")+uuid.uuid4().hex[:8])
                folder.mkdir(parents=True, exist_ok=False)
                write(folder / "forward_plan.json", plan.as_dict())
                write(folder / "reset_plan.json", reset.as_dict())
                try:
                    if not hardware.armed:
                        hardware.arm()
                    fresh = hardware.state()
                    if np.max(np.abs(fresh[:5]-poses["home"][:5])) > spec["execution"]["home_tolerance_rad"]:
                        raise ValueError("Arm moved away from home during preparation")
                    stable_layout(hardware, spec, stop)
                    plan = plan_for(spec, app, poses, fresh, limits, velocity, acceleration)
                    write(folder / "forward_plan.json", plan.as_dict())
                    with (folder / "forward.jsonl").open("x") as audit:
                        execute_plan(hardware, plan, spec, stop, audit, dataset)
                    result = stable_layout(hardware, spec, stop, reverse=True)
                    q, frames, _ = hardware.snapshot(spec["execution"])
                    stop.check()
                    terminal, _ = hardware.command(q)
                    dataset.add_frame(frame_for(q, terminal, frames, spec["task"], done=True))
                    dataset.save_episode(parallel_encoding=False)
                    write(folder / "result.json", {"accepted": True, "verification": result})
                except BaseException as error:
                    try:
                        hardware.release()
                    finally:
                        reject_pending(dataset, folder)
                        write(folder / "result.json", {"accepted": False, "error": repr(error)})
                    raise
                print(f"Accepted episode {attempt+1}/{count}; returning cube to source", flush=True)
                # Reset is logged as robot motion but never mixed with forward training examples.
                try:
                    stable_layout(hardware, spec, stop, reverse=True)
                    reset = plan_for(spec, app, poses, hardware.state(), limits, velocity, acceleration, True)
                    write(folder / "reset_plan.json", reset.as_dict())
                    with (folder / "reset.jsonl").open("x") as audit:
                        execute_plan(hardware, reset, spec, stop, audit)
                    stable_layout(hardware, spec, stop)
                    write(folder / "reset_result.json", {"success": True})
                except BaseException as error:
                    write(folder / "reset_result.json", {"success": False, "error": repr(error)})
                    raise
                hardware.release()
                if attempt + 1 < count:
                    input("Моторы освобождены. Верните руку в home, кубик на исходную точку; Enter — следующий эпизод: ")
                    stop.check()
        finally:
            try:
                hardware.release()
            finally:
                if dataset is not None:
                    dataset.finalize()


def preview(spec, app, mapping, limits, velocity, acceleration):
    document, poses = poses_for(spec, mapping, limits)
    initial = poses["home"].copy()
    forward = plan_for(spec, app, poses, initial, limits, velocity, acceleration)
    reverse = plan_for(spec, app, poses, forward.actions[-1], limits, velocity, acceleration, True)
    output = Path(spec["audit_dir"]) / "preview"
    write(output / "forward.json", forward.as_dict())
    write(output / "reverse.json", reverse.as_dict())
    print(f"Forward {len(forward.actions)/app.control_hz:.1f}s; reset {len(reverse.actions)/app.control_hz:.1f}s. Plans: {output}")


TEACH_HINTS = {
    "home": "Пустой захват; рука вне зон кубика и цели, обе области видны камере.",
    "pick_approach": "Открытый захват над кубиком на исходной точке, с запасом высоты.",
    "pick": "Кубик стоит на исходной точке между открытыми пальцами; не зажимайте его.",
    "transfer": "Высокая промежуточная поза; можно без кубика, оставьте место для переноса.",
    "place_approach": "Захват над выбранной точкой отпускания на красной мишени.",
    "place": "Кубик стоит на мишени между открытыми пальцами; поза подходит для обратного захвата.",
    "gripper_open": "Пустой захват раскрыт достаточно для кубика; положение остальных суставов не важно.",
    "gripper_closed": "Закройте ПУСТОЙ захват, без кубика между пальцами; положение руки не важно.",
}


def teaching_document(spec):
    path = Path(spec["poses_path"])
    profile_id = read(spec["coordinate_profile"])["profile_id"]
    doc = read(path) if path.exists() else {"profile_id": profile_id, "joint_names": JOINTS, "poses": {}}
    if doc["profile_id"] != profile_id or doc["joint_names"] != JOINTS:
        raise ValueError("Existing teaching file uses another coordinate profile")
    return path, doc


def release_for_teaching(hardware):
    print("Поддерживайте руку: после отключения torque она не удерживает собственный вес.")
    if input("Введите FREE, чтобы отключить torque для ручной записи: ").strip() != "FREE":
        raise RuntimeError("Torque release cancelled")
    hardware.robot.bus.disable_torque()
    print("Torque отключён и останется отключённым после выхода. Поддерживайте руку.")


def capture_teaching_pose(hardware, path, doc, name, spec, limits):
    values = []
    for _ in range(5):
        values.append(hardware.state())
        time.sleep(0.05)
    if np.max(np.ptp(values, axis=0)) > 0.02:
        raise ValueError("Удерживайте руку неподвижно перед сохранением позы")
    q, frames, _ = hardware.snapshot(spec["execution"])
    if np.max(np.ptp([*values, q], axis=0)) > 0.02:
        raise ValueError("Рука сместилась при получении снимка; повторите запись")
    if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
        raise ValueError("Measured pose is outside configured/calibrated joint limits")
    for camera, image in frames.items():
        out = path.parent / "teaching_images" / f"{name}_{camera}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
            raise IOError(f"Cannot save teaching image: {out}")
    doc["poses"][name] = q.tolist()
    doc["updated_utc"] = datetime.now(timezone.utc).isoformat()
    write(path, doc)
    print(f"Сохранена {name}: {q.tolist()}", flush=True)


def teach(args, spec, app, mapping, limits):
    path, doc = teaching_document(spec)
    if args.pose in doc["poses"] and not args.overwrite:
        raise ValueError("Pose exists; use --overwrite to replace this pose")
    print(f"{args.pose}: {TEACH_HINTS[args.pose]}", flush=True)
    with Hardware(app, mapping) as hardware:
        if args.release:
            release_for_teaching(hardware)
            input("Move the supported arm to the teaching pose, hold it still, then press Enter: ")
        capture_teaching_pose(hardware, path, doc, args.pose, spec, limits)


def teach_sequence(args, spec, app, mapping, limits):
    path, doc = teaching_document(spec)
    names = list(POSES)
    pending = [name for name in names if args.overwrite or name not in doc["poses"]]
    if not pending:
        print(f"Все {len(names)} поз уже сохранены. Для повторной записи добавьте --overwrite.")
        return
    print(f"Последовательная запись: {len(pending)} поз. Enter — сохранить, q — выйти.")
    print(f"Каждая поза сохраняется сразу в {path}; повторный запуск продолжит незаписанные.")
    with Hardware(app, mapping) as hardware:
        if args.release:
            release_for_teaching(hardware)
        for index, name in enumerate(pending, 1):
            print(f"\n[{index}/{len(pending)}] {name}\n{TEACH_HINTS[name]}", flush=True)
            while True:
                answer = input("Установите позу, удерживайте руку неподвижно и нажмите Enter (q — выход): ").strip().lower()
                if answer == "q":
                    print("Запись прервана. Сохранённые позы остаются в файле.")
                    return
                if answer:
                    print("Нажмите Enter для записи или введите q для выхода.")
                    continue
                try:
                    capture_teaching_pose(hardware, path, doc, name, spec, limits)
                    break
                except (ValueError, TimeoutError) as error:
                    print(f"Поза не сохранена: {error}. Исправьте положение и повторите Enter.")
    print(f"Все {len(names)} поз сохранены. Верните кубик на исходную точку, цель оставьте пустой, руку — в home.")


def regions(args, spec, app, mapping):
    with Hardware(app, mapping) as hardware:
        selected = {}
        for key in ("source", "target"):
            location = "исходную точку захвата" if key == "source" else "записанную точку отпускания на платформе"
            input(f"Поставьте кубик вручную на {location}, уберите руку из кадра и нажмите Enter: ")
            _, frames, _ = hardware.snapshot(spec["execution"])
            image = frames["front"]
            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            roi = cv2.selectROI(f"{key}: select the entire blue cube; Enter", bgr, False)
            cv2.destroyAllWindows()
            if not roi[2] or not roi[3]:
                raise RuntimeError("ROI selection cancelled")
            detection = roi_detection(image, roi, spec["vision"]["blue_hsv"], spec["vision"]["min_blue_fraction"])
            if not detection["present"]:
                raise ValueError(f"No blue cube detected in {key}; references were not changed")
            selected[key + "_roi"] = [int(x) for x in roi]
            selected[key + "_center"] = detection["center"]
        # Different ROIs must not overlap or verification becomes ambiguous.
        a, b = selected["source_roi"], selected["target_roi"]
        if max(a[0], b[0]) < min(a[0]+a[2], b[0]+b[2]) and max(a[1], b[1]) < min(a[1]+a[3], b[1]+b[3]):
            raise ValueError("Source and target ROIs must not overlap")
        spec["vision"].update(selected)
        Path(args.config).write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True))
        print("Saved regions and measured blue-pixel centers. No motor commands sent.")
        print("Верните кубик на исходную точку, платформу оставьте пустой, руку — в home.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["snapshot", "teach", "teach-sequence", "regions", "preview", "check", "collect"])
    parser.add_argument("--config", default="configs/auto-real.yaml")
    parser.add_argument("--pose", choices=POSES)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--release", action="store_true", help="Teach only: explicitly release torque after FREE confirmation")
    parser.add_argument("--execute", action="store_true", help="Enable physical collection after typing COLLECT")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--episodes", type=int)
    args = parser.parse_args()
    if args.command == "teach" and not args.pose:
        parser.error("teach requires --pose")
    if args.execute and args.command != "collect":
        parser.error("--execute is only valid for collect")
    if args.release and args.command not in ("teach", "teach-sequence"):
        parser.error("--release is only valid for teach and teach-sequence")
    spec, app, mapping, limits, velocity, acceleration = configuration(args.config)
    if args.command == "snapshot":
        with Hardware(app, mapping) as hardware:
            q, frames, stamps = hardware.snapshot(spec["execution"])
            output = Path(spec["audit_dir"]) / "snapshot"
            output.mkdir(parents=True, exist_ok=True)
            modes = {n: hardware.robot.bus.read("Operating_Mode", n, normalize=False) for n in JOINTS}
            write(output / "state.json", {"joint_names": JOINTS, "state_rad": q.tolist(),
                  "camera_receive_s": stamps, "operating_modes": modes, "motor_commands_sent": False})
            for name, image in frames.items():
                cv2.imwrite(str(output / f"{name}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            print("Saved read-only snapshot:", output)
    elif args.command == "teach":
        teach(args, spec, app, mapping, limits)
    elif args.command == "teach-sequence":
        teach_sequence(args, spec, app, mapping, limits)
    elif args.command == "regions":
        regions(args, spec, app, mapping)
    elif args.command == "preview":
        preview(spec, app, mapping, limits, velocity, acceleration)
    elif args.command == "check":
        preview(spec, app, mapping, limits, velocity, acceleration)
        with Hardware(app, mapping) as hardware:
            result = stable_layout(hardware, spec)
            _, poses = poses_for(spec, mapping, limits)
            if np.max(np.abs(hardware.state()[:5]-poses["home"][:5])) > spec["execution"]["home_tolerance_rad"]:
                raise ValueError("Arm is not at taught home")
            print("Checks passed; cube at source, target empty, cameras fresh, home valid:", result)
    else:
        collect(args, spec, app, mapping, limits, velocity, acceleration)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("Ввод прерван. Уже записанные позы сохранены.")
    except (ValueError, RuntimeError, TimeoutError, InterruptedError, FileNotFoundError) as error:
        raise SystemExit(str(error))
