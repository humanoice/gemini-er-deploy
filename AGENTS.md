# Overview
This RoboParty deployment uses the OpenAI Responses API to locate targets in camera images.

Our goal is to 
1. Run the script to make the robot to be able to listen and speak in real-time conversation. 
2. It can interact and talk with humans.
3. The tool calls it can use from voice are
3.1 Order the robot to walk to something, insert as a prompt (walk_to) into GPT-6.3 Astra. Voice can stop the robot from walking.
3.2 (Removed) Dancing with policy_wave.onnx. Noina declines waving and dancing and greets in words only.
3.3 GPT-Live answers from live video. For a fresh check (look), GPT-6.3 Astra answers from the current camera picture. The robot does not move.
3.4 Ask it to find something (find). The robot turns on the spot until Astra sees the target, then faces it. It does not walk to it.


## Stack
Robot - RP0
Computer -  RDK X5 
Camera -  Realsense D435i
Microphone - reSpeaker XVF3800 With Case – USB 4-Mic Array
Speaker - generic 3.5mm jax speaker which will connect to reSpeaker directly

Real-time conversation - GPT-Live (gpt-live-1.2) with WebRTC audio and live RGB video

## ENV
contains
OPENAI_API_KEY

## Robot name
Noina (Noi-Na) or น้อยหน่า in Thai.