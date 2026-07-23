from os import listdir, path
import numpy as np
import scipy, cv2, os, sys, argparse, audio
import json, subprocess, random, string
from tqdm import tqdm
from glob import glob
import torch, face_detection
from models import Wav2Lip
import platform
import time

# ── DEBUG HELPER ──────────────────────────────────────────────────────────────
DEBUG = True

def dbg(msg):
    if DEBUG:
        ts = time.strftime("%H:%M:%S")
        print(f"  [DBG {ts}] {msg}", flush=True)

def dbg_face_summary(predictions, tag=""):
    total = len(predictions)
    none_count = sum(1 for p in predictions if p is None)
    detected = total - none_count
    none_indices = [i for i, p in enumerate(predictions) if p is None]
    print(f"\n  [FACE SUMMARY{' ' + tag if tag else ''}]", flush=True)
    print(f"    Total frames processed : {total}", flush=True)
    print(f"    Faces detected         : {detected} ({100*detected/total:.1f}%)", flush=True)
    print(f"    Frames with NO face    : {none_count} ({100*none_count/total:.1f}%)", flush=True)
    if none_indices:
        show = none_indices[:10]
        suffix = f"  ... and {len(none_indices)-10} more" if len(none_indices) > 10 else ""
        print(f"    Missing frame indices  : {show}{suffix}", flush=True)
        runs = []
        run_start = none_indices[0]
        run_end   = none_indices[0]
        for idx in none_indices[1:]:
            if idx == run_end + 1:
                run_end = idx
            else:
                runs.append((run_start, run_end))
                run_start = run_end = idx
        runs.append((run_start, run_end))
        print(f"    Consecutive missing runs (start,end): {runs[:10]}", flush=True)
    print(flush=True)

# ─────────────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser(description='Inference code to lip-sync videos in the wild using Wav2Lip models')

parser.add_argument('--checkpoint_path', type=str, 
					help='Name of saved checkpoint to load weights from', required=True)
parser.add_argument('--face', type=str, 
					help='Filepath of video/image that contains faces to use', required=True)
parser.add_argument('--audio', type=str, 
					help='Filepath of video/audio file to use as raw audio source', required=True)
parser.add_argument('--outfile', type=str, help='Video path to save result. See default for an e.g.', 
								default='results/result_voice.mp4')
parser.add_argument('--static', type=bool, 
					help='If True, then use only first video frame for inference', default=False)
parser.add_argument('--fps', type=float, help='Can be specified only if input is a static image (default: 25)', 
					default=25., required=False)
parser.add_argument('--pads', nargs='+', type=int, default=[0, 10, 0, 0], 
					help='Padding (top, bottom, left, right). Please adjust to include chin at least')
parser.add_argument('--face_det_batch_size', type=int, 
					help='Batch size for face detection', default=16)
parser.add_argument('--wav2lip_batch_size', type=int, help='Batch size for Wav2Lip model(s)', default=128)
parser.add_argument('--resize_factor', default=1, type=int, 
			help='Reduce the resolution by this factor. Sometimes, best results are obtained at 480p or 720p')
parser.add_argument('--crop', nargs='+', type=int, default=[0, -1, 0, -1], 
					help='Crop video to a smaller region (top, bottom, left, right). Applied after resize_factor and rotate arg. '
					'Useful if multiple face present. -1 implies the value will be auto-inferred based on height, width')
parser.add_argument('--box', nargs='+', type=int, default=[-1, -1, -1, -1], 
					help='Specify a constant bounding box for the face. Use only as a last resort if the face is not detected.'
					'Also, might work only if the face is not moving around much. Syntax: (top, bottom, left, right).')
parser.add_argument('--rotate', default=False, action='store_true',
					help='Sometimes videos taken from a phone can be flipped 90deg. If true, will flip video right by 90deg.'
					'Use if you get a flipped result, despite feeding a normal looking video')
parser.add_argument('--nosmooth', default=False, action='store_true',
					help='Prevent smoothing face detections over a short temporal window')

args = parser.parse_args()
args.img_size = 96

if os.path.isfile(args.face) and args.face.split('.')[1] in ['jpg', 'png', 'jpeg']:
	args.static = True

def get_smoothened_boxes(boxes, T):
	for i in range(len(boxes)):
		if i + T > len(boxes):
			window = boxes[len(boxes) - T:]
		else:
			window = boxes[i : i + T]
		boxes[i] = np.mean(window, axis=0)
	return boxes

def face_detect(images):
	print(f"\n  [face_detect] Starting detection on {len(images)} frames...", flush=True)
	dbg(f"Device: {device}  |  face_det_batch_size: {args.face_det_batch_size}  |  frame shape: {images[0].shape}")

	detector = face_detection.FaceAlignment(face_detection.LandmarksType._2D,
											flip_input=False, device=device)
	dbg("FaceAlignment detector initialised OK")

	batch_size = args.face_det_batch_size
	while 1:
		predictions = []
		try:
			total_batches = (len(images) + batch_size - 1) // batch_size
			for bi, i in enumerate(range(0, len(images), batch_size)):
				batch = images[i:i + batch_size]
				if bi % 50 == 0:
					dbg(f"  Batch {bi+1}/{total_batches}: frames {i}-{i+len(batch)-1}")
				batch_preds = detector.get_detections_for_batch(np.array(batch))
				predictions.extend(batch_preds)
		except RuntimeError as e:
			print(f"\n  [face_detect] RuntimeError: {e}", flush=True)
			if batch_size == 1:
				raise RuntimeError('Image too big to run face detection on GPU. Please use the --resize_factor argument')
			batch_size //= 2
			print(f'  [face_detect] OOM - halving batch size to {batch_size} and retrying...', flush=True)
			continue
		break

	dbg_face_summary(predictions, tag="raw detector output")

	# ── FIX 1: backfill leading None predictions with the first good detection ──
	# The original code crashed if predictions[0] was None because last_good_rect
	# starts as None and there's no forward-looking fallback.
	first_good_idx = next((i for i, p in enumerate(predictions) if p is not None), None)

	if first_good_idx is None:
		cv2.imwrite('temp/faulty_frame.jpg', images[len(images) // 2])
		print(f"\n  [face_detect] FATAL: No face found in ANY of the {len(images)} frames!", flush=True)
		print(f"  [face_detect] Mid-video frame saved to temp/faulty_frame.jpg for inspection.", flush=True)
		print(f"  [face_detect] Possible causes:", flush=True)
		print(f"    1. Wrong video file - does it actually show a person's face?", flush=True)
		print(f"    2. Face too small - try --resize_factor 2 to downscale", flush=True)
		print(f"    3. Face at extreme angle or occluded throughout", flush=True)
		print(f"    4. Lighting too dark or blown out", flush=True)
		raise ValueError('Face not detected in any frame!')

	if first_good_idx > 0:
		print(f"\n  [face_detect] NOTE: First {first_good_idx} frame(s) had no face.", flush=True)
		print(f"  [face_detect] Backfilling frames 0-{first_good_idx-1} with detection from frame {first_good_idx}.", flush=True)
		for i in range(first_good_idx):
			predictions[i] = predictions[first_good_idx]  # ← backfill with nearest good detection

	# ── Build crops ───────────────────────────────────────────────────────────
	results = []
	pady1, pady2, padx1, padx2 = args.pads
	dbg(f"Applying pads: top={pady1} bottom={pady2} left={padx1} right={padx2}")
	fallback_used = 0
	last_good_rect = None

	for fi, (rect, image) in enumerate(zip(predictions, images)):
		if rect is None:
			# Mid-video missing frame - reuse last good (always safe now since frame 0 is guaranteed good)
			rect = last_good_rect
			fallback_used += 1
			if fallback_used <= 5 or fallback_used % 50 == 0:
				dbg(f"Frame {fi}: face=None -> fallback reuse #{fallback_used}")
		else:
			last_good_rect = rect

		y1 = max(0, rect[1] - pady1)
		y2 = min(image.shape[0], rect[3] + pady2)
		x1 = max(0, rect[0] - padx1)
		x2 = min(image.shape[1], rect[2] + padx2)
		results.append([x1, y1, x2, y2])

	print(f"  [face_detect] Done. Mid-video fallback reuses: {fallback_used}", flush=True)

	boxes = np.array(results)
	if not args.nosmooth:
		dbg("Smoothing boxes with T=5 window...")
		boxes = get_smoothened_boxes(boxes, T=5)

	results = [[image[y1: y2, x1:x2], (y1, y2, x1, x2)] for image, (x1, y1, x2, y2) in zip(images, boxes)]

	bad_crops = [(i, r[1]) for i, r in enumerate(results) if r[0].size == 0]
	if bad_crops:
		print(f"\n  [face_detect] WARNING: {len(bad_crops)} frame(s) produced empty crops!", flush=True)
		for idx, coords in bad_crops[:5]:
			print(f"    Frame {idx}: coords={coords}", flush=True)

	del detector
	return results

def datagen(frames, mels):
	print(f"\n  [datagen] frames={len(frames)}, mel_chunks={len(mels)}", flush=True)

	# ── FIX 2: loop video frames when dubbed audio is longer than the source video ──
	# This happens when the translated language speaks slower than the original
	# (e.g. English -> Hindi via edge-tts). Without this, face_detect gets called
	# on an empty or recycled frame list and crashes with "Face not detected".
	if len(mels) > len(frames):
		loops_needed = -(-len(mels) // len(frames))  # ceiling division
		print(f"  [datagen] Audio longer than video: {len(mels)} mel chunks vs {len(frames)} frames.", flush=True)
		print(f"  [datagen] Looping video x{loops_needed} to cover full audio length.", flush=True)
		frames = (frames * loops_needed)[:len(mels)]
		print(f"  [datagen] frames after looping: {len(frames)}", flush=True)

	img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []

	if args.box[0] == -1:
		if not args.static:
			dbg("Calling face_detect on all frames (non-static mode)...")
			face_det_results = face_detect(frames)
		else:
			dbg("Static mode: calling face_detect on first frame only...")
			face_det_results = face_detect([frames[0]])
	else:
		print(f'  [datagen] Using specified bounding box: {args.box}', flush=True)
		y1, y2, x1, x2 = args.box
		face_det_results = [[f[y1: y2, x1:x2], (y1, y2, x1, x2)] for f in frames]

	dbg(f"face_det_results ready: {len(face_det_results)} entries")
	yielded_batches = 0

	for i, m in enumerate(mels):
		idx = 0 if args.static else i % len(frames)
		frame_to_save = frames[idx].copy()
		face_copy   = face_det_results[idx][0].copy()
		coords_copy = face_det_results[idx][1]

		if face_copy.size == 0:
			dbg(f"mel {i}: face crop is EMPTY at frame idx {idx}, coords={coords_copy}")

		face_resized = cv2.resize(face_copy, (args.img_size, args.img_size))

		img_batch.append(face_resized)
		mel_batch.append(m)
		frame_batch.append(frame_to_save)
		coords_batch.append(coords_copy)

		if len(img_batch) >= args.wav2lip_batch_size:
			img_batch, mel_batch = np.asarray(img_batch), np.asarray(mel_batch)
			img_masked = img_batch.copy()
			img_masked[:, args.img_size//2:] = 0
			img_batch = np.concatenate((img_masked, img_batch), axis=3) / 255.
			mel_batch = np.reshape(mel_batch, [len(mel_batch), mel_batch.shape[1], mel_batch.shape[2], 1])
			yielded_batches += 1
			yield img_batch, mel_batch, frame_batch, coords_batch
			img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []

	if len(img_batch) > 0:
		img_batch, mel_batch = np.asarray(img_batch), np.asarray(mel_batch)
		img_masked = img_batch.copy()
		img_masked[:, args.img_size//2:] = 0
		img_batch = np.concatenate((img_masked, img_batch), axis=3) / 255.
		mel_batch = np.reshape(mel_batch, [len(mel_batch), mel_batch.shape[1], mel_batch.shape[2], 1])
		yielded_batches += 1
		yield img_batch, mel_batch, frame_batch, coords_batch

	print(f"  [datagen] Done. Total batches yielded: {yielded_batches}", flush=True)

mel_step_size = 16
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Using {} for inference.'.format(device))

def _load(checkpoint_path):
	dbg(f"Loading checkpoint: {checkpoint_path}")
	if device == 'cuda':
		checkpoint = torch.load(checkpoint_path)
	else:
		checkpoint = torch.load(checkpoint_path,
								map_location=lambda storage, loc: storage)
	return checkpoint

def load_model(path):
	model = Wav2Lip()
	print("Load checkpoint from: {}".format(path))
	checkpoint = _load(path)
	s = checkpoint["state_dict"]
	new_s = {}
	for k, v in s.items():
		new_s[k.replace('module.', '')] = v
	model.load_state_dict(new_s)
	model = model.to(device)
	return model.eval()

def main():
	print("\n" + "="*60, flush=True)
	print(" Wav2Lip Inference - DEBUG MODE", flush=True)
	print("="*60, flush=True)
	print(f"  face         : {args.face}", flush=True)
	print(f"  audio        : {args.audio}", flush=True)
	print(f"  outfile      : {args.outfile}", flush=True)
	print(f"  pads         : {args.pads}", flush=True)
	print(f"  box          : {args.box}", flush=True)
	print(f"  nosmooth     : {args.nosmooth}", flush=True)
	print(f"  resize_factor: {args.resize_factor}", flush=True)
	print(f"  wav2lip_bs   : {args.wav2lip_batch_size}", flush=True)
	print(f"  face_det_bs  : {args.face_det_batch_size}", flush=True)
	print("="*60 + "\n", flush=True)

	if not os.path.isfile(args.face):
		raise ValueError('--face argument must be a valid path to video/image file')

	elif args.face.split('.')[1] in ['jpg', 'png', 'jpeg']:
		full_frames = [cv2.imread(args.face)]
		fps = args.fps
	else:
		video_stream = cv2.VideoCapture(args.face)
		fps = video_stream.get(cv2.CAP_PROP_FPS)
		total_vid_frames = int(video_stream.get(cv2.CAP_PROP_FRAME_COUNT))
		vid_w = int(video_stream.get(cv2.CAP_PROP_FRAME_WIDTH))
		vid_h = int(video_stream.get(cv2.CAP_PROP_FRAME_HEIGHT))
		duration_s = total_vid_frames / fps if fps > 0 else 0

		print(f"  [video] File      : {args.face}", flush=True)
		print(f"  [video] Resolution: {vid_w}x{vid_h}", flush=True)
		print(f"  [video] FPS       : {fps:.2f}", flush=True)
		print(f"  [video] Frames    : {total_vid_frames}", flush=True)
		print(f"  [video] Duration  : {duration_s:.1f}s ({duration_s/60:.1f} min)\n", flush=True)

		print('Reading video frames...', flush=True)
		full_frames = []
		frame_idx = 0
		while 1:
			still_reading, frame = video_stream.read()
			if not still_reading:
				video_stream.release()
				break
			if frame_idx % 500 == 0:
				dbg(f"Read frame {frame_idx}/{total_vid_frames} ...")
			if args.resize_factor > 1:
				frame = cv2.resize(frame, (frame.shape[1]//args.resize_factor, frame.shape[0]//args.resize_factor))
			if args.rotate:
				frame = cv2.rotate(frame, cv2.cv2.ROTATE_90_CLOCKWISE)
			y1, y2, x1, x2 = args.crop
			if x2 == -1: x2 = frame.shape[1]
			if y2 == -1: y2 = frame.shape[0]
			frame = frame[y1:y2, x1:x2]
			full_frames.append(frame)
			frame_idx += 1

		print(f"  [video] Frames actually read: {len(full_frames)}", flush=True)

	print("Number of frames available for inference: " + str(len(full_frames)))

	if not args.audio.endswith('.wav'):
		print('Extracting raw audio...', flush=True)
		command = 'ffmpeg -y -i {} -strict -2 {}'.format(args.audio, 'temp/temp.wav')
		subprocess.call(command, shell=True)
		args.audio = 'temp/temp.wav'

	print(f"\n  [audio] Loading wav: {args.audio}", flush=True)
	wav = audio.load_wav(args.audio, 16000)
	dbg(f"wav samples: {len(wav)}, duration: {len(wav)/16000:.1f}s")
	mel = audio.melspectrogram(wav)
	print(f"  [audio] mel shape: {mel.shape}", flush=True)

	if np.isnan(mel.reshape(-1)).sum() > 0:
		raise ValueError('Mel contains nan! Using a TTS voice? Add a small epsilon noise to the wav file and try again')

	mel_chunks = []
	mel_idx_multiplier = 80. / fps
	i = 0
	while 1:
		start_idx = int(i * mel_idx_multiplier)
		if start_idx + mel_step_size > len(mel[0]):
			mel_chunks.append(mel[:, len(mel[0]) - mel_step_size:])
			break
		mel_chunks.append(mel[:, start_idx : start_idx + mel_step_size])
		i += 1

	print(f"  [audio] mel_chunks : {len(mel_chunks)}", flush=True)
	print(f"  [video] full_frames: {len(full_frames)}", flush=True)

	audio_dur = len(wav) / 16000
	video_dur = len(full_frames) / fps
	print(f"\n  [sync check] audio duration : {audio_dur:.1f}s", flush=True)
	print(f"  [sync check] video duration : {video_dur:.1f}s", flush=True)
	if audio_dur > video_dur:
		print(f"  [sync check] Audio is {audio_dur - video_dur:.1f}s LONGER -> frames will be looped in datagen.", flush=True)
	elif video_dur > audio_dur + 1:
		print(f"  [sync check] Video is {video_dur - audio_dur:.1f}s longer -> trimming frames to mel_chunks.", flush=True)

	# Only trim when video is longer than audio; looping is handled inside datagen
	if len(full_frames) > len(mel_chunks):
		full_frames = full_frames[:len(mel_chunks)]
		print(f"  [video] full_frames trimmed to: {len(full_frames)}", flush=True)
	else:
		print(f"  [video] full_frames kept at: {len(full_frames)} (datagen will loop if needed)", flush=True)

	batch_size = args.wav2lip_batch_size
	gen = datagen(full_frames.copy(), mel_chunks)

	print("\n  [inference] Starting Wav2Lip inference loop...", flush=True)
	t0 = time.time()

	for i, (img_batch, mel_batch, frames, coords) in enumerate(tqdm(gen,
											total=int(np.ceil(float(len(mel_chunks)) / batch_size)))):
		if i == 0:
			model = load_model(args.checkpoint_path)
			print("Model loaded")
			frame_h, frame_w = full_frames[0].shape[:-1]
			dbg(f"Output video: {frame_w}x{frame_h} @ {fps:.2f} fps")
			out = cv2.VideoWriter('temp/result.mp4',
									cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_w, frame_h))
			if not out.isOpened():
				print("  [inference] ERROR: VideoWriter failed to open!", flush=True)

		if i % 20 == 0:
			dbg(f"Inference batch {i} - elapsed {time.time()-t0:.1f}s")

		img_batch = torch.FloatTensor(np.transpose(img_batch, (0, 3, 1, 2))).to(device)
		mel_batch = torch.FloatTensor(np.transpose(mel_batch, (0, 3, 1, 2))).to(device)

		with torch.no_grad():
			pred = model(mel_batch, img_batch)

		pred = pred.cpu().numpy().transpose(0, 2, 3, 1) * 255.

		for p, f, c in zip(pred, frames, coords):
			y1, y2, x1, x2 = c
			p = cv2.resize(p.astype(np.uint8), (x2 - x1, y2 - y1))
			f[y1:y2, x1:x2] = p
			out.write(f)

	out.release()
	print(f"\n  [inference] All batches done. Elapsed: {time.time()-t0:.1f}s", flush=True)

	command = 'ffmpeg -y -i {} -i {} -strict -2 -q:v 1 {}'.format(args.audio, 'temp/result.mp4', args.outfile)
	print(f"  [ffmpeg] {command}", flush=True)
	subprocess.call(command, shell=True)

	print(f"\n✓ Done! Output saved to: {args.outfile}", flush=True)

if __name__ == '__main__':
	main()