# er_goto

Tell the RPO humanoid "walk to the chair": `er_goto` asks GPT-6.3 Astra where the chair is in the RealSense image, then walks the robot there by publishing `/cmd_vel`, stopping about 0.5 m in front of it. The RPO runs BeyondMimic and takes velocity commands after the operator presses **Y**.

## How it works

The node keeps walking while Astra thinks. An answer takes seconds, so the control loop never waits for one:

1. **LOOK** (background thread): send the newest RGB frame to Astra (`[y, x]`, normalized 0-1000), convert the point to a bearing (camera intrinsics) and a distance (median of the aligned depth around the pixel). One LOOK is in flight at a time; the next starts as soon as one returns, unless it would answer only after the robot has reached `stop_dist`.
2. **Dead reckoning**: the control loop adds up the velocities it publishes into a pose. Each answer is placed using the pose at the moment its photo was taken, so an answer that is seconds old still gives the bearing and distance from where the robot is now.
3. **PURSUE** at `publish_rate`: `angular.z = k_turn * bearing` (capped at `turn_speed`) while walking at up to `walk_speed`, slower when misaligned and over the last `slow_dist`, never below `min_walk_speed`; turn in place when the bearing exceeds `turn_in_place_angle`.
4. **STAND** (zero, then a standing LOOK after `settle_time`) only when needed: at the start; when dead reckoning reaches `stop_dist`; when the newest answer's photo is older than `max_blind_time` or the robot walked `max_blind_dist` since; when the path is blocked; after the watchdog fired. The standing LOOK decides: **DONE** within `stop_dist + arrive_tol` and `align_tol`, otherwise back to PURSUE, or SEARCH if the target is not visible. A moving LOOK still in flight when the robot stops sends it on if the target is still ahead; it finishes the run only if photographed within `arrive_tol` of where the robot stopped, and after a blocked path only a standing LOOK decides.
5. **SEARCH**: rotate left for `search_turn_time`, then STAND. Give up after `max_search` standing LOOKs in a row without the target, `max_stalls` standing LOOKs in a row that show the robot got less than `min_progress` of its dead-reckoned walk closer, `max_iterations` LOOKs or `max_run_time` seconds.

Astra never outputs velocities: local code turns its point into motion. A LOOK taken while walking that misses the target is ignored; the robot keeps going on the newest answer within the limits of step 4.

| Path | Purpose |
| --- | --- |
| `er_goto/node.py` | ROS node: camera subscriptions, `/cmd_vel` publisher, state machine, watchdog, signal handling, `er_goto>` prompt |
| `er_goto/vision_client.py` | Astra call with timeout and retry, JSON parsing (code fences), `[y, x]` to pixel |
| `er_goto/scene.py` | Background camera observations, local change detection and expiry for GPT-Live |
| `er_goto/geometry.py` | Image decoding, pixel to bearing/distance, obstacle check (pure functions) |
| `er_goto/control.py` | Dead reckoning, pursuit law, STAND / PURSUE / SEARCH state machine (`Navigator`), prompt and command-to-target parsing (no ROS) |
| `config/realsense_d435i_rgbd.yaml` | RealSense config: colour on, depth aligned to colour, 640x480 at 15 fps |
| `config/params.yaml` | All tunables |
| `launch/er_goto.launch.py` | One target, then exit: starts the node with `params.yaml`; `target`, `dry_run`, `save_debug_images` arguments |
| `scripts/snapshot_test.py` | Camera-free: Astra on saved photos, draws the points, prints latency |
| `test/` | Unit tests for geometry, parsing and decisions |
| `../tools/start_er_goto.sh` | Sets the DDS environment, builds, starts the camera in `screen`, runs the node with the `er_goto>` prompt |

## Setup on the RDK X5

These steps assume the robot already walks with the gamepad via `./tools/start_robot.sh` and the RealSense SDK (librealsense2 2.58 or newer) is installed. Plug the D435i into a USB 3 port.

**1. Submodules.** Run `git submodule update --init --recursive` so that `src/camera/thirdparty/realsense-ros` exists; `start_er_goto.sh` builds the RealSense ROS wrapper from it on first use.

**2. Python packages.**

```bash
sudo apt install -y python3-opencv python3-numpy python3-pytest
pip3 install --user 'openai>=2'
```

Avoid `pip install opencv-python` on the robot: it pulls numpy 2, which breaks ROS Humble's Python packages built against the system numpy.

**3. API key.** In the repository root, copy `.env.example` to `.env` and set `OPENAI_API_KEY`. `.env` is git-ignored; `start_er_goto.sh` and `snapshot_test.py` read it.

## Voice mode on the RDK X5

Connect the XVF3800 to the X5 over USB and the powered speaker to the array's 3.5 mm output. Use the 16 kHz USB firmware. Voice mode captures processed channel 0 and plays replies through the same device so its acoustic echo canceller receives the playback signal. [reSpeaker setup](https://wiki.seeedstudio.com/respeaker_xvf3800_introduction/)

Install the voice dependencies in the Python environment used by the ROS node:

```bash
sudo apt install -y libportaudio2
python3 -m pip install --user sounddevice 'websockets>=14,<17'
python3 -m sounddevice
./tools/start_er_goto.sh --voice --dry-run
```

The launcher selects a duplex device named reSpeaker or XVF3800. If discovery is ambiguous, set `RESPEAKER_DEVICE` to the exact index from `python3 -m sounddevice`. Once the log says GPT-Live is listening, speak naturally. GPT-Live handles the language, including switches during conversation. Microphone audio goes to OpenAI for the duration of the session. GPT-Live delegates to a Responses backend with three tools: `walk_to` for explicit movement requests and stops, `find` to turn on the spot until a target is in view, and `look` for questions that need a fresh frame. By default Astra also receives a camera image every four seconds during idle voice mode, including silence and dry runs. [GPT-Live delegation](https://developers.openai.com/api/docs/guides/live-delegation)

With the robot off and the camera running, check the following on `/cmd_vel_test`:

1. Ask an ordinary question and interrupt the reply. Verify you hear a response in your language and the robot's own voice never triggers walking.
2. Ask Noina to walk to the red chair in your language. While it is pursuing, ask for a different destination. Check for zero velocity before it looks for the replacement.
3. Ask Noina to stop walking during pursuit and while Astra is processing an image. Verify zero velocity followed by silence on the topic. Time the spoken command to the first zero separately from the locally accepted stop to the first zero (one control tick during pursuit).
4. Unplug the mic or disconnect the network mid-walk. After the failure is detected the node publishes zero and exits. Restart the script and verify it waits for a fresh spoken command.
5. Say “Walk to the chair.” Simulate arrival by bringing the camera to the configured stopping distance. Voice waving is off, so `policy_wave.onnx` is never requested.
6. Wait for `Background camera view updated`. Check for silence until you ask “What do you see?” Expect a direct answer. Ask about a missing object or explicitly request a recheck and expect a `look` call and `ASK` log. Turn the camera to a different scene and check for expiry and a new description. Ask during pursuit and verify the pursuit continues.
7. Ask Noina to find an object. Only turn commands appear (`linear.x` stays 0). Turn the camera toward the object between looks and verify the search ends with `found`; leave it out of view and verify `not found` after `max_search` looks. Ask her to stop during a search.

### Seeing and finding

When `continuous_vision` is enabled, the voice session sends the latest RGB frame to Astra every `scene_interval` seconds (4 by default). At most `scene_max_inflight` requests (2) run in parallel. The application keeps the observation in memory and sends changed descriptions to GPT-Live as silent context. It saves no background images. Set `continuous_vision: false` in `config/params.yaml` before startup for on-demand vision only.

After `scene_max_age` seconds (4 from capture), loss of camera input or a large change in the thumbnail, the node tells GPT-Live the old view has expired. Small changes may escape detection. Request a fresh look for details, reading, precise counts or changes. Omitted items require a fresh check. GPT-Live decides whether to use an observation, so verify the result in conversation.

By default `scene_pause_during_motion` suspends new background requests throughout a walk or search. The session invalidates the view when a command starts and refreshes from a new frame after it ends. Navigation always uses its own Astra localization and aligned depth.

`look` never enters the command queue, so it cannot replace or interrupt a walk. It sends the newest RGB frame (at most 2 s old) and the question to Astra at `ask_reasoning_effort` on its own thread. The tool call returns at once and the answer follows as spoken commentary, so a spoken stop never waits behind a camera question. Only the newest question is answered aloud.

`find` runs the same loop as a walk with walking turned off: a standing LOOK, then SEARCH turns of `search_turn_time` until a LOOK shows the target. The robot then turns to face it by dead reckoning and reports `found` with the depth distance when there is one. After `max_search` standing LOOKs without the target it reports `not found`. It never publishes a forward speed, and a stop or a new command ends it like a walk.

On the live RPO, `/inference_node/wave` (`std_srvs/srv/SetBool`) starts one hand wave on `true` and cancels a voice wave on `false`. The launcher patches the pinned inference sources before building. Inference selects `policy_wave.onnx` by name, plays `wave.npz` once, then switches back to walking. **Y** takes back control and **B** pauses inference during a voice wave.

After the dry run, repeat on the crane, then follow the existing floor test. Use `./tools/start_robot.sh` and `./tools/start_er_goto.sh --voice` for these stages. Keep the gamepad in hand. A spoken stop depends on audio capture, the network and model latency. **Y** takes back control locally. Ctrl+C stops the node and ends the voice session.

## Running

```bash
./tools/start_robot.sh                     # RPO BeyondMimic
./tools/start_er_goto.sh                   # opens the er_goto> prompt
```

Type where to go at the prompt; the node stays running between commands:

```
er_goto> go to the black chair     # walks there and stops in front of it
er_goto> walk to the lady          # next target, after arrival or mid-walk
er_goto> stop                      # stand still and wait (also: halt, s)
er_goto> quit                      # or Ctrl+D: stand still and exit (also: exit, q)
```

A command typed while the robot walks replaces the current target: the robot stops, looks for the new one and heads there. Between commands the node publishes zero once and then nothing, so the robot stands. **Ctrl+C** stops the robot and exits at any time. `help` repeats the commands. Log lines print over the prompt; you can type anyway. Words after the options run as the first command: `./tools/start_er_goto.sh walk to the red chair`.

Then, on the gamepad:

1. Start the policy as usual and let the robot stand.
2. Press **Y** to hand control to `/cmd_vel`. Until then the robot ignores `er_goto`.
3. Keep the gamepad in hand. **Y** takes control back instantly; **B** pauses inference.

When a target is reached or the node gives up, it waits for the next command. The camera keeps running in `er_camera_session` after the script exits; stop it with `screen -S er_camera_session -X quit`. Do not run `tools/start_camera.sh` at the same time: it opens the same camera with the parkour config (the script refuses to start if it is running).

Options: `--dry-run` publishes to `/cmd_vel_test` (robot not needed), `--debug-images` saves each LOOK frame with the Astra point to `~/er_goto_debug/<time>-<target>/`, one folder per command, `--restart-camera` restarts the camera session.

Without the script, after sourcing ROS, `install/setup.bash` and the DDS variables from `start_robot.sh`:

```bash
ros2 launch realsense2_camera rs_launch.py config_file:=$PWD/er_goto/config/realsense_d435i_rgbd.yaml
# prompt (ros2 run, because ros2 launch does not pass the terminal's input to the node):
ros2 run er_goto er_goto_node --ros-args --params-file $PWD/er_goto/config/params.yaml -p interactive:=true -p dry_run:=true
# one target, then exit:
ros2 launch er_goto er_goto.launch.py target:=chair dry_run:=true save_debug_images:=true
```

## Safety

`inference_node` keeps the last `/cmd_vel` it received forever; there is no timeout. If `er_goto` stops publishing mid-walk, the robot keeps walking. The node therefore:

- publishes from one control loop at `publish_rate`; Astra runs on a daemon thread and never publishes, and exiting never waits for it;
- runs a watchdog thread that publishes zero if the control loop stops publishing for `watchdog_timeout`; the loop then stands and looks again;
- walks on one answer for at most `max_blind_time` seconds since its photo and `max_blind_dist` metres, then stands and asks again;
- publishes zero on normal exit, on any exception and on SIGINT/SIGTERM/SIGHUP, and at the prompt after every command (arrived, gave up, error, `stop`, or replaced by a new command); a new target always starts with a standing LOOK;
- clamps commands to `max_linear_x` / `max_angular_z`, which must stay inside the BeyondMimic walking limits (0.6 m/s, 0.8 rad/s);
- checks on every tick that walks forward for RGB or depth frames older than `max_frame_age`, and, when `obstacle_dist` is above 0, for an obstacle (anything closer than `obstacle_dist` in the centre third / lower two thirds of the depth image, or too few valid depth pixels); the obstacle check is off by default (`obstacle_dist: 0.0`) so the robot can walk up close to the target; a blocked path stops the robot for a standing LOOK, and the run gives up if it is still blocked, unless that LOOK shows the robot has arrived;
- on an Astra timeout or error (`vision_timeout`, `vision_retries`) keeps going on the newest answer within those limits, asks again, and gives up after `max_api_errors` failures in a row; a rejected request (bad key, unknown model) stops the run and returns to the prompt;
- caps the run with `max_iterations`, `max_search` and `max_run_time`, and logs every LOOK (standing or moving, label, pixel, bearing, distance, latency), every stop with its reason, and the command after each answer.

Dead reckoning assumes the robot moves as commanded. A humanoid usually covers less, so the robot stops a little short and the standing LOOK sends it on; the blind limits bound how far an error can grow. A robot that does not walk at all (the gait steps in place below its slowest speed, or Y was not pressed) would reach `stop_dist` on paper every cycle until depth noise passed for arrival, so each standing LOOK is compared with the previous one: walks shorter than 0.2 m add up first, and `max_stalls` comparisons in a row showing the robot less than `min_progress` of the walk closer end the run (off in a dry run). It also ignores the gait's response lag, so a robot that tracks commands closely can coast up to about 0.15 m past `stop_dist`, ending about 0.35 m from the target; with the obstacle check off nothing stops it closer, so the operator is the backstop. An answer is used until the next one arrives, so both limits must cover two Astra latencies (`max_blind_time` > 2 x latency, `max_blind_dist` > `walk_speed` x 2 x latency), or the robot stops on every answer.

A killed process (`kill -9`, power loss of the computer running it) cannot publish zero. The operator must hold the gamepad and press **Y** to take control back.

Camera frames are sent to OpenAI’s Responses API.

## Test plan

Each stage must pass before the next; never skip to the floor test.

| Stage | Setup | Pass criteria |
| --- | --- | --- |
| 1. Unit tests | Laptop, no ROS: `cd er_goto && python3 -m pytest test` | All pass |
| 2. Snapshot | Laptop, saved room photos: `python3 er_goto/scripts/snapshot_test.py --target chair photos/*.jpg`, then `--ask "what do you see?"` and `--ask "do you see a chair?"` in place of `--target chair` | Chair marked correctly on 5 of 5 photos; answers match the photos; median latency recorded for both |
| 3. Camera dry run | RDK X5 + camera, robot off: `./tools/start_er_goto.sh --dry-run --debug-images chair` | Holding the camera, bearing sign and distance (within about 15 % of a tape measure) are correct; commands stream at about `publish_rate` on `/cmd_vel_test` only (`ros2 topic hz /cmd_vel_test`). Nothing moves, so dead reckoning drifts: expect PURSUE / STAND cycles rather than DONE (the progress check is off in a dry run). Typing `walk to the lady` mid-run logs `Leaving "chair"`, stands and looks for the lady (new debug folder); `stop` publishes zero and `/cmd_vel_test` goes quiet; `quit`, Ctrl+D and Ctrl+C exit and the terminal still echoes |
| 4. Crane | Robot hanging, BeyondMimic running, Y pressed | Legs step in the commanded direction and keep stepping while Astra thinks; Ctrl+C or `stop` mid-walk returns the legs to stepping in place, and a new target typed mid-walk stops them before turning; `kill -9` mid-walk keeps the last command until the operator presses Y |
| 5. Floor | Open area, chair 2-3 m away, operator holding the gamepad | Robot walks without stopping between answers and ends 0.5 m (± 0.15 m) in front of the chair; also with the chair starting 90 deg to the side |

In stage 5, `STAND: walked ... since the newest fix` or `STAND: newest fix is ... old` on most answers means Astra is slower than the blind limits allow: raise them a little or lower `walk_speed`. `Gave up: robot is not walking as commanded` means the legs step but the robot does not cover ground: check that Y handed control to `/cmd_vel`, then find the slowest speed that walks (publish a constant `linear.x` for 3 s with `ros2 topic pub -r 20 /cmd_vel ...`, then zero) and raise `min_walk_speed` to it. If the robot often stops well short or overshoots turns, the gait follows commands less closely than dead reckoning assumes; integrating the D435i gyro (`enable_gyro` in `realsense_d435i_rgbd.yaml`) for yaw would be the next step. If the robot turns the wrong way in stage 4, fix the sign in `geometry.pixel_to_bearing` and rerun stage 3. If the camera is not mounted facing straight ahead, set `camera_yaw_offset` (rad, + = camera turned left). The math assumes a roughly level camera: if it is pitched down at the floor, distances read long and the floor itself can trip the obstacle check if it is on, so check both in stage 3 and tune `stop_dist` / `obstacle_dist`. If `distance` is often unknown (thin chair legs), a later improvement is to ask Astra for a bounding box and take depth from its lower centre.

## Parameters

For existing ROS parameter overrides, rename `thinking_level` to `reasoning_effort`, `gemini_timeout` to `vision_timeout`, and `gemini_retries` to `vision_retries`.

All tunables are in `config/params.yaml` with comments. Main defaults: `stop_dist` 0.5 m, obstacle check off (`obstacle_dist` 0), `walk_speed` 0.35 m/s, `turn_speed` 0.5 rad/s, `k_turn` 1.5, `turn_in_place_angle` 0.5 rad, `max_blind_time` 10 s, `max_blind_dist` 2.5 m, `reasoning_effort` medium (`ask_reasoning_effort` medium for spoken camera questions), `service_tier` fast, 15 s Astra timeout. `max_linear_x` / `max_angular_z` (0.5 / 0.6) are the node's clamps, below the policy's own limits (0.6 / 0.8). Topic names, `depth_scale`, `jpeg_quality` and `debug_dir` have defaults in `node.py` and can be overridden the same way.
