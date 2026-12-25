<img width="1672" height="810" alt="s-example" src="https://github.com/user-attachments/assets/3224164f-4e12-4740-bb95-0614dcf83b75" />

# LoRA Score (ComfyUI node)

## Install
1. Unzip into `ComfyUI/custom_nodes/`.
2. With ComfyUI's Python: `python -m pip install -r requirements.txt`
   If you already have `opencv-python` or `opencv-contrib-python` 4.10 or newer,
   delete the OpenCV line first, so two OpenCV packages don't overwrite each other.
3. Install ONNX Runtime for your GPU (skip if it is already installed):
   - NVIDIA: `python -m pip install onnxruntime-gpu`
   - AMD or Intel on Windows: `python -m pip install onnxruntime-directml`
   Keep only one onnxruntime package. The plain `onnxruntime` one is CPU only and
   can hide the GPU one: uninstall both, then install the GPU one again.
4. Restart ComfyUI. The node is under **LoRA Score**.

Models download on first use into `ComfyUI/models/lora_score/`.
You can copy the files from your desktop program's `models` folder there.

## Wiring
| Input | Connect |
| --- | --- |
| test_images | Video frames, an image batch, or one image |
| reference_images | One image, a batch, or an image list (sizes may differ) |
| reference_audio | A recording of the real voice (optional) |
| test_audio | The generated video's audio (optional, needed for voice) |

Connect `report` to a text preview node and the graphs to Preview Image.
Set `fps` to match your video. `frames_to_sample` = 0 scores every image.

With one test image, the face graph compares it with each reference
(best 8 shown). With several, it plots similarity across them.

## GPU
With `device` on `auto`, face detection and recognition use the GPU if ONNX Runtime
offers one. The report and console say which was used. Voice runs on the CPU.

## Same-person lines and text size
`face_same_person_line` defaults to 0.363 (OpenCV's published value).
`voice_same_person_line` defaults to 0.45, measured on a small set of clean English
and Chinese recordings. Check both against real and different people from your own
material. `graph_font_size` sets the text size in the graphs (default 20 points).
