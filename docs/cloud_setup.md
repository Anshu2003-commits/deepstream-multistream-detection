# Cloud GPU setup (AWS g4dn.xlarge, NVIDIA T4)

Budget: about $0.53 an hour on demand in us-east-1 (check your region). The full benchmark plus demo takes 3–4 hours including engine builds. **Stop the instance when you finish**; a stopped instance only costs its disk (about $0.08/GB-month).

## 1. GPU quota (new AWS accounts start at zero)

Service Quotas → Amazon EC2 → "Running On-Demand G and VT instances" → request **4** vCPUs. Approval usually takes a few hours to a day, so request it first.

## 2. Launch

- AMI: **Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)**. It ships the NVIDIA driver, Docker and the NVIDIA Container Toolkit.
- Instance type: `g4dn.xlarge` (4 vCPU, 16 GB RAM, 1× T4 16 GB).
- Storage: 100 GB gp3 (the DeepStream image is about 20 GB).
- Security group: SSH (22) from **My IP** only. Don't open RTSP or Kafka ports to the internet; use the SSH tunnel below.

## 3. Connect and check

```bash
ssh -i key.pem -L 8555:localhost:8555 ubuntu@<public-ip>   # -L forwards the RTSP view to your laptop
nvidia-smi                                                  # should list Tesla T4
docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 nvidia-smi
docker compose version || sudo apt-get install -y docker-compose-plugin
sudo apt-get install -y ffmpeg
```

## 4. Get the code and models onto the machine

```bash
git clone https://github.com/<you>/deepstream-multistream-detection.git
cd deepstream-multistream-detection
# from your laptop, in another terminal:
scp -i key.pem best.onnx labels.txt calib_images.zip ubuntu@<public-ip>:~/deepstream-multistream-detection/deepstream/models/
```

Then continue with README step 3.

## 5. Watch the live view on your laptop

With the SSH tunnel open, open VLC → Media → Open Network Stream → `rtsp://localhost:8555/ds-test`. Under Tools → Preferences → Input/Codecs, set "RTSP over TCP" so the stream passes through the tunnel.

## 6. Bring results home, then stop

```bash
scp -i key.pem -r ubuntu@<public-ip>:~/deepstream-multistream-detection/results .
```

EC2 console → Instance state → **Stop** (or Terminate if you're done with it).

## Other providers

Any Linux machine with an NVIDIA T4, A10, L4 or RTX card, a recent driver (535 or newer) and Docker with the NVIDIA Container Toolkit works the same way: Google Cloud `n1-standard-4` + T4, Azure `NC4as_T4_v3`, or your own PC with an NVIDIA card running Ubuntu. Results differ by GPU, so always report which one you used.
