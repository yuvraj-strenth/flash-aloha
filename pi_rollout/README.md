# Local PiperX Pi0.5 rollout

`pi05_rollout.py --local-checkpoint` loads a LeRobot Pi0.5 checkpoint and its saved
preprocessor/postprocessor in the rollout process. It keeps the existing
`SmoothedPolicySession` asynchronous chunk scheduling and sigmoid blending. It
uses the same `Masker` and tuned PiperX calibration that produced the masked
training videos. Images remain native 640×480 through masking and shared BGR to
RGB conversion; LeRobot's Pi0.5 model owns its 224×224 resize on both training
and inference. State and velocity come from the same observation.

Local checkpoints default to `configs/piperx_pi05_local.yaml`: 10 execution
steps and 40 overlap steps at 60 Hz, allowing about 667 ms per async request within
the checkpoint's 50-action horizon. The remote profile retains its 20-step
overlap. An explicit `--config` overrides this selection. Requests that exceed
the selected overlap still stop execution.

Use the Python 3.12 LeRobot environment. The repository `.venv` has an older
LeRobot version that rejects this checkpoint's config. This command is an
offline timing diagnostic using recorded frames, with no robot connection.
From the repository root:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=src:src/kdl_parser/kdl_parser_py:. \
/home/thor/miniforge3/envs/lerobot_env2/bin/python pi_rollout/pi05_rollout.py \
  --local-checkpoint /home/thor/.cache/huggingface/hub/models--Deviant65--pi05_piper_final_v3/snapshots/57df922652f7deaa7f063850f12c8cf413fb9127/checkpoints/009000/pretrained_model \
  --checkpoint-fps 60 --no-rtc --prompt 'pick up the blue box' \
  --dry-run --dry-run-dataset-dir data/piperx_single
```

The prompt above is the task label in the local masked PiperX dataset; confirm
it matches the dataset used for this checkpoint. The local path defaults to `end_effector` with
`calibration/masking/piperx/masking.tuned.yaml`, as confirmed for this
checkpoint. Pass `--masking-config` explicitly if its training calibration was
stored elsewhere. `--checkpoint-fps` asserts the training action rate; it does
not set the rollout rate. The checkpoint's training dataset, PiperX task, and
recorded episodes are 60 Hz. Passing `--checkpoint-fps 15` fails before model
loading. Playing the 60 Hz action sequence at 15 Hz would change its timing.

A recorded-data run using the previous 25-execution/25-overlap profile and two warm-up queries completed
579 simulated action steps and submitted 25 policy queries over 600 loop
iterations. All 23 handoffs used the configured 25-step overlap, and no request
exceeded the 417 ms deadline. A subsequent live run exceeded that deadline,
and a later run exceeded the 30-step (500 ms) deadline. The local default now
allows about 667 ms. The new profile's live timing remains unverified. Earlier
20-step (333 ms) overlap runs exceeded their deadline.

## Live PiperX rollout

Start the RealSense camera server in a separate terminal and leave it running:

```bash
/home/thor/miniforge3/envs/lerobot_env2/bin/python \
  src/camera_utils/camera_server_realsense.py --no-robologger
```

The overhead camera publishes 640×480 at 60 fps and the wrist camera publishes
640×480 at 30 fps, as configured in `src/config/cameras/cam_config.yaml`.
These are camera capture rates; policy actions still run at 60 Hz. The capture
contract checks actual frame timestamps and rejects stale or skewed frames.

Run the same command without `--dry-run` after both camera streams are
available. This opens `can0` (the USB-to-CAN adapter), enables the PiperX arm,
and holds its freshly measured joint and gripper positions as the start pose;
it does not require a saved start-position file or move to one at startup.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=src:src/kdl_parser/kdl_parser_py:. \
/home/thor/miniforge3/envs/lerobot_env2/bin/python pi_rollout/pi05_rollout.py \
  --local-checkpoint /home/thor/.cache/huggingface/hub/models--Deviant65--pi05_piper_final_v3/snapshots/57df922652f7deaa7f063850f12c8cf413fb9127/checkpoints/009000/pretrained_model \
  --checkpoint-fps 60 --no-rtc --prompt 'pick up the blue box'
```

Press `c` to start or pause, `s` or `f` to finish an episode, and `q` to quit.
During pauses and while a policy chunk is pending, the arm holds the latest
commanded target. The local session discards pending chunks across a pause.
The first local warm-up query initializes CUDA; the second must fit the
local profile's 40-step (~667 ms) overlap before the rollout starts. The
existing PiperX adapter reads joint angles, gripper width, and motor speeds
from separate SDK feedback results, as explicitly approved for this live mode.
The OpenPI WebSocket mode is unchanged.
