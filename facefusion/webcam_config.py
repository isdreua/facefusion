import os
import re
from copy import deepcopy
from functools import lru_cache
from typing import Any, Dict, List, Optional

from facefusion import logger
from facefusion.json import format_json, read_json
from facefusion.common_helper import is_windows
from facefusion.filesystem import get_file_name, is_image, resolve_file_paths
from facefusion.normalizer import normalize_color, normalize_space


DEFAULT_WEBCAM_CONFIG : Dict[str, Any] =\
{
	'auto_start': False,
	'device_id': 0,
	'mode': 'inline',
	'headless_mode': 'v4l2',
	'resolution': '320x240',
	'fps': 30,
	'frame_skipping': 'adaptive',
	'content_analysis_interval': 1,
	'bypassed_processors': [],
	'performance_overlay': 'none',
	'webcam_inline_preview_resolution': '640x480',
	'webcam_execution_thread_count': 2,
	'webcam_face_enhancer_worker_count': 0,
	'webcam_camera_backend': 'auto',
	'webcam_output_resolution': 'copy',
	'webcam_crop_size': 'none',
	'webcam_crop_offset_x': 0,
	'webcam_crop_offset_y': 0,
	'webcam_crop_upscale': True,
	'webcam_window_fullscreen': False,
	'webcam_window_display': 0,
	'webcam_window_resolution': 'native',
	'webcam_window_high_dpi': False,
	'webcam_control_window': False,
	'webcam_mirror_window': False,
	'webcam_mirror_window_fullscreen': False,
	'webcam_mirror_window_display': 0,
	'webcam_face_preview_window': 'control',
	'webcam_blackout_overlay': False,
	'webcam_raw_window': False,
	'webcam_raw_window_fullscreen': False,
	'webcam_raw_window_display': 0,
	'webcam_frame_generation': 'none',
	'webcam_source_faces': {},
	'webcam_source_faces_directory': None,
	'webcam_source_face': None
}
DEFAULT_SOURCE_FACE_NAME = 'default'
# The sentinel that selects no source face at all. sanitize_source_face_name keeps only
# alphanumerics, '-' and '_', so no face file can ever sanitize into this name and claim it
NO_SOURCE_FACE_NAME = '(none)'
WEBCAM_MODES = [ 'inline', 'udp', 'v4l2', 'window' ]
WEBCAM_RESOLUTIONS = [ '320x240', '640x480', '800x600', '1024x768', '1280x720', '1280x960', '1920x1080', '240x320', '480x640', '600x800', '768x1024', '720x1280', '960x1280', '1080x1920' ]
# A typed capture resolution is held to what a camera mode can be: both sides even, which every real
# mode is and the udp output's yuv420p encoder requires, and within what a capture device reports
WEBCAM_RESOLUTION_RANGE = (16, 7680)
WEBCAM_RESOLUTION_PATTERN = re.compile(r'^(\d+)\s*[x*\u00d7]\s*(\d+)$')
WEBCAM_FRAME_SKIPPING_MODES = [ 'adaptive', 'disabled', '1-in-2', '1-in-3' ]
# How many seconds apart the stream samples a frame for content analysis. The check runs either
# way; this only sets how much of the device it is allowed to take while it does
WEBCAM_CONTENT_ANALYSIS_INTERVALS = list(range(1, 31))
WEBCAM_PERFORMANCE_OVERLAYS = [ 'none', 'simple', 'advanced' ]
# NVIDIA frame generation quality, or none. It needs an ada or blackwell gpu and the nvidia-vfx
# bindings, and it only reaches the outputs that have a writer, so the inline preview never gets it
WEBCAM_FRAME_GENERATION_MODES = [ 'none', 'low', 'medium', 'high' ]
# 0 leaves the placement to the window manager; 1 and up pin the window, windowed and fullscreen
# alike, to that display, counted from 1 in the order SDL lists them
WEBCAM_WINDOW_DISPLAYS = [ 0, 1, 2, 3, 4, 5, 6, 7, 8 ]
# How the output window draws: native at the display's real pixels, output forced to the output
# resolution one pixel for one, fullscreen in a display mode of that size (window_process.WINDOW_RESOLUTIONS)
WEBCAM_WINDOW_RESOLUTIONS = [ 'native', 'output' ]
# Where the face picture of a face switch is shown in window mode: the control window only, or the
# control window and the output window
WEBCAM_FACE_PREVIEW_WINDOWS = [ 'control', 'control_output' ]
# Processors skipped for the frame while staying loaded on the device, so a comparison costs a
# click rather than a model reload. Read off the modules directory the same way the processors
# checkbox group does, so the two lists cannot disagree; a name that is not in the running chain is
# simply never matched
WEBCAM_BYPASSED_PROCESSORS = [ get_file_name(file_path) for file_path in resolve_file_paths('facefusion/processors/modules') ]
WEBCAM_INLINE_PREVIEW_RESOLUTIONS = [ 'native', '320x240', '640x480', '960x540', '240x320', '480x640', '540x960' ]
WEBCAM_CAMERA_BACKENDS = [ 'auto', 'msmf', 'dshow' ] if is_windows() else [ 'auto' ]
WEBCAM_OUTPUT_SCALES = [ 'x2', 'x3', 'x4' ]
WEBCAM_OUTPUT_RESOLUTIONS = [ 'copy' ] + WEBCAM_OUTPUT_SCALES + WEBCAM_RESOLUTIONS
# The part of the camera picture the stream works on, none for all of it. Typed sizes are accepted on
# the same terms as a capture resolution; where the box sits is checked against the capture
# resolution when a stream starts, since that is the one thing a size alone cannot be checked against
WEBCAM_CROP_SIZES = [ 'none' ] + WEBCAM_RESOLUTIONS
# Headless has no browser to stream into, so inline is the one mode it cannot serve
WEBCAM_HEADLESS_MODES = [ webcam_mode for webcam_mode in WEBCAM_MODES if webcam_mode != 'inline' ]
WEBCAM_CONFIG_OPTIONS =\
{
	'auto_start': [ True, False ],
	'device_id': list(range(0, 10)),
	'mode': WEBCAM_MODES,
	'headless_mode': WEBCAM_HEADLESS_MODES,
	'resolution': WEBCAM_RESOLUTIONS,
	'fps': list(range(1, 31)),
	'frame_skipping': WEBCAM_FRAME_SKIPPING_MODES,
	'content_analysis_interval': WEBCAM_CONTENT_ANALYSIS_INTERVALS,
	'bypassed_processors': WEBCAM_BYPASSED_PROCESSORS,
	'performance_overlay': WEBCAM_PERFORMANCE_OVERLAYS,
	'webcam_inline_preview_resolution': WEBCAM_INLINE_PREVIEW_RESOLUTIONS,
	'webcam_execution_thread_count': list(range(1, 9)),
	'webcam_face_enhancer_worker_count': list(range(0, 9)),
	'webcam_camera_backend': WEBCAM_CAMERA_BACKENDS,
	'webcam_output_resolution': WEBCAM_OUTPUT_RESOLUTIONS,
	'webcam_crop_size': WEBCAM_CROP_SIZES,
	'webcam_crop_upscale': [ True, False ],
	'webcam_window_fullscreen': [ True, False ],
	'webcam_window_display': WEBCAM_WINDOW_DISPLAYS,
	'webcam_window_resolution': WEBCAM_WINDOW_RESOLUTIONS,
	'webcam_window_high_dpi': [ True, False ],
	'webcam_control_window': [ True, False ],
	'webcam_mirror_window': [ True, False ],
	'webcam_mirror_window_fullscreen': [ True, False ],
	'webcam_mirror_window_display': WEBCAM_WINDOW_DISPLAYS,
	'webcam_face_preview_window': WEBCAM_FACE_PREVIEW_WINDOWS,
	'webcam_blackout_overlay': [ True, False ],
	'webcam_raw_window': [ True, False ],
	'webcam_raw_window_fullscreen': [ True, False ],
	'webcam_raw_window_display': WEBCAM_WINDOW_DISPLAYS,
	'webcam_frame_generation': WEBCAM_FRAME_GENERATION_MODES
}
# These settings reach code that needs a fixed length tuple, and create_box_mask is lru_cached so a
# list is not even hashable; args.py normalizes them on the cli path and this path must match
WEBCAM_STATE_NORMALIZERS =\
{
	'face_mask_padding': normalize_space,
	'background_remover_fill_color': normalize_color,
	'background_remover_despill_color': normalize_color
}
WEBCAM_STATE_KEYS =\
[
	'source_paths', 'processors', 'execution_device_ids', 'execution_providers', 'execution_thread_count', 'video_memory_strategy',
	'face_detector_model', 'face_detector_size', 'face_detector_angles', 'face_detector_score', 'face_landmarker_model', 'face_landmarker_score',
	'face_selector_mode', 'face_selector_order', 'face_selector_age_start', 'face_selector_age_end', 'face_selector_gender', 'face_selector_race',
	'face_mask_types', 'face_mask_areas', 'face_mask_regions', 'face_mask_blur', 'face_mask_padding',
	'age_modifier_model', 'age_modifier_direction', 'background_remover_model', 'background_remover_fill_color', 'background_remover_despill_color',
	'deep_swapper_model', 'deep_swapper_morph', 'deep_swapper_mask_types', 'deep_swapper_mask_erode', 'deep_swapper_mask_blur', 'deep_swapper_color_transfer', 'expression_restorer_model', 'expression_restorer_factor', 'expression_restorer_areas',
	'face_debugger_items', 'face_editor_model', 'face_editor_eyebrow_direction', 'face_editor_eye_gaze_horizontal', 'face_editor_eye_gaze_vertical',
	'face_editor_eye_open_ratio', 'face_editor_head_pitch', 'face_editor_head_roll', 'face_editor_head_yaw', 'face_editor_lip_open_ratio',
	'face_editor_mouth_grim', 'face_editor_mouth_position_horizontal', 'face_editor_mouth_position_vertical', 'face_editor_mouth_pout',
	'face_editor_mouth_purse', 'face_editor_mouth_smile', 'face_enhancer_model', 'face_enhancer_blend', 'face_enhancer_weight',
	'face_swapper_model', 'face_swapper_pixel_boost', 'face_swapper_weight', 'frame_colorizer_model', 'frame_colorizer_blend',
	'frame_colorizer_size', 'frame_enhancer_model', 'frame_enhancer_blend', 'lip_syncer_model', 'lip_syncer_weight'
]


@lru_cache()
def load_webcam_config(config_path : str) -> Dict[str, Any]:
	# Deep rather than shallow: the defaults hold a mutable face groups dict, and a shallow copy
	# would hand every caller a reference to the module level default
	webcam_config = deepcopy(DEFAULT_WEBCAM_CONFIG)
	content = read_json(config_path) if config_path else None

	if not isinstance(content, dict):
		return webcam_config
	if isinstance(content.get('auto_start'), bool):
		webcam_config['auto_start'] = content.get('auto_start')
	if isinstance(content.get('device_id'), int) and content.get('device_id') >= 0:
		webcam_config['device_id'] = content.get('device_id')
	if content.get('mode') in WEBCAM_MODES:
		webcam_config['mode'] = content.get('mode')
	if content.get('headless_mode') in WEBCAM_HEADLESS_MODES:
		webcam_config['headless_mode'] = content.get('headless_mode')
	if normalize_webcam_resolution(content.get('resolution')):
		webcam_config['resolution'] = normalize_webcam_resolution(content.get('resolution'))
	if isinstance(content.get('fps'), int) and 1 <= content.get('fps') <= 30:
		webcam_config['fps'] = content.get('fps')
	if content.get('frame_skipping') in WEBCAM_FRAME_SKIPPING_MODES:
		webcam_config['frame_skipping'] = content.get('frame_skipping')
	if content.get('content_analysis_interval') in WEBCAM_CONTENT_ANALYSIS_INTERVALS:
		webcam_config['content_analysis_interval'] = content.get('content_analysis_interval')
	if isinstance(content.get('bypassed_processors'), list):
		webcam_config['bypassed_processors'] = [ processor for processor in content.get('bypassed_processors') if processor in WEBCAM_BYPASSED_PROCESSORS ]
	if content.get('performance_overlay') in WEBCAM_PERFORMANCE_OVERLAYS:
		webcam_config['performance_overlay'] = content.get('performance_overlay')
	if content.get('webcam_inline_preview_resolution') in WEBCAM_INLINE_PREVIEW_RESOLUTIONS:
		webcam_config['webcam_inline_preview_resolution'] = content.get('webcam_inline_preview_resolution')
	if isinstance(content.get('webcam_execution_thread_count'), int) and 1 <= content.get('webcam_execution_thread_count') <= 8:
		webcam_config['webcam_execution_thread_count'] = content.get('webcam_execution_thread_count')
	if isinstance(content.get('webcam_face_enhancer_worker_count'), int) and 0 <= content.get('webcam_face_enhancer_worker_count') <= 8:
		webcam_config['webcam_face_enhancer_worker_count'] = content.get('webcam_face_enhancer_worker_count')
	if content.get('webcam_camera_backend') in WEBCAM_CAMERA_BACKENDS:
		webcam_config['webcam_camera_backend'] = content.get('webcam_camera_backend')
	if content.get('webcam_output_resolution') in WEBCAM_OUTPUT_RESOLUTIONS:
		webcam_config['webcam_output_resolution'] = content.get('webcam_output_resolution')
	if normalize_webcam_crop_size(content.get('webcam_crop_size')):
		webcam_config['webcam_crop_size'] = normalize_webcam_crop_size(content.get('webcam_crop_size'))
	if normalize_webcam_crop_offset(content.get('webcam_crop_offset_x')) is not None:
		webcam_config['webcam_crop_offset_x'] = normalize_webcam_crop_offset(content.get('webcam_crop_offset_x'))
	if normalize_webcam_crop_offset(content.get('webcam_crop_offset_y')) is not None:
		webcam_config['webcam_crop_offset_y'] = normalize_webcam_crop_offset(content.get('webcam_crop_offset_y'))
	if isinstance(content.get('webcam_crop_upscale'), bool):
		webcam_config['webcam_crop_upscale'] = content.get('webcam_crop_upscale')
	if isinstance(content.get('webcam_window_fullscreen'), bool):
		webcam_config['webcam_window_fullscreen'] = content.get('webcam_window_fullscreen')
	if isinstance(content.get('webcam_window_display'), int) and not isinstance(content.get('webcam_window_display'), bool) and content.get('webcam_window_display') in WEBCAM_WINDOW_DISPLAYS:
		webcam_config['webcam_window_display'] = content.get('webcam_window_display')
	if content.get('webcam_window_resolution') in WEBCAM_WINDOW_RESOLUTIONS:
		webcam_config['webcam_window_resolution'] = content.get('webcam_window_resolution')
	if isinstance(content.get('webcam_window_high_dpi'), bool):
		webcam_config['webcam_window_high_dpi'] = content.get('webcam_window_high_dpi')
	if isinstance(content.get('webcam_control_window'), bool):
		webcam_config['webcam_control_window'] = content.get('webcam_control_window')
	if isinstance(content.get('webcam_mirror_window'), bool):
		webcam_config['webcam_mirror_window'] = content.get('webcam_mirror_window')
	if isinstance(content.get('webcam_mirror_window_fullscreen'), bool):
		webcam_config['webcam_mirror_window_fullscreen'] = content.get('webcam_mirror_window_fullscreen')
	if isinstance(content.get('webcam_mirror_window_display'), int) and not isinstance(content.get('webcam_mirror_window_display'), bool) and content.get('webcam_mirror_window_display') in WEBCAM_WINDOW_DISPLAYS:
		webcam_config['webcam_mirror_window_display'] = content.get('webcam_mirror_window_display')
	if content.get('webcam_face_preview_window') in WEBCAM_FACE_PREVIEW_WINDOWS:
		webcam_config['webcam_face_preview_window'] = content.get('webcam_face_preview_window')
	if isinstance(content.get('webcam_blackout_overlay'), bool):
		webcam_config['webcam_blackout_overlay'] = content.get('webcam_blackout_overlay')
	if isinstance(content.get('webcam_raw_window'), bool):
		webcam_config['webcam_raw_window'] = content.get('webcam_raw_window')
	if isinstance(content.get('webcam_raw_window_fullscreen'), bool):
		webcam_config['webcam_raw_window_fullscreen'] = content.get('webcam_raw_window_fullscreen')
	if isinstance(content.get('webcam_raw_window_display'), int) and not isinstance(content.get('webcam_raw_window_display'), bool) and content.get('webcam_raw_window_display') in WEBCAM_WINDOW_DISPLAYS:
		webcam_config['webcam_raw_window_display'] = content.get('webcam_raw_window_display')
	if content.get('webcam_frame_generation') in WEBCAM_FRAME_GENERATION_MODES:
		webcam_config['webcam_frame_generation'] = content.get('webcam_frame_generation')
	if isinstance(content.get('webcam_source_faces_directory'), str):
		webcam_config['webcam_source_faces_directory'] = content.get('webcam_source_faces_directory')
	source_faces = resolve_source_face_directory(webcam_config.get('webcam_source_faces_directory'))
	if isinstance(content.get('webcam_source_faces'), dict):
		source_faces.update(normalize_source_faces(content.get('webcam_source_faces')))
	webcam_config['webcam_source_faces'] = source_faces
	if content.get('webcam_source_face') in webcam_config.get('webcam_source_faces'):
		webcam_config['webcam_source_face'] = content.get('webcam_source_face')

	return webcam_config


# The presets pass unchanged; anything else is accepted when it spells an even width and height in
# range, written the way people type one, and comes back in the WIDTHxHEIGHT form unpack_resolution reads
def normalize_webcam_resolution(resolution : Any) -> Optional[str]:
	if not isinstance(resolution, str):
		return None
	if resolution in WEBCAM_RESOLUTIONS:
		return resolution

	resolution_match = WEBCAM_RESOLUTION_PATTERN.match(resolution.strip().lower())
	if not resolution_match:
		return None
	width, height = int(resolution_match.group(1)), int(resolution_match.group(2))
	if all(WEBCAM_RESOLUTION_RANGE[0] <= side <= WEBCAM_RESOLUTION_RANGE[1] and side % 2 == 0 for side in (width, height)):
		return str(width) + 'x' + str(height)
	return None


# none, or a size read the way a capture resolution is: even sides in range, written WIDTHxHEIGHT
def normalize_webcam_crop_size(crop_size : Any) -> Optional[str]:
	if isinstance(crop_size, str) and crop_size.strip().lower() == 'none':
		return 'none'
	return normalize_webcam_resolution(crop_size)


# A whole number of pixels from the left or top edge. Booleans are ints to python and are refused, and
# so is anything past the largest capture side, which no box could start at
def normalize_webcam_crop_offset(crop_offset : Any) -> Optional[int]:
	if isinstance(crop_offset, int) and not isinstance(crop_offset, bool) and 0 <= crop_offset <= WEBCAM_RESOLUTION_RANGE[1]:
		return crop_offset
	return None


# A face group holds every photo of one identity, so a group with no usable path is dropped rather
# than kept as a selectable entry that would swap nothing
def normalize_source_faces(content : Dict[str, Any]) -> Dict[str, List[str]]:
	source_faces = {}

	for face_name, source_paths in content.items():
		if isinstance(face_name, str) and face_name and isinstance(source_paths, list):
			source_paths = [ source_path for source_path in source_paths if isinstance(source_path, str) and source_path ]
			if source_paths:
				source_faces[face_name] = source_paths

	return source_faces


def apply_webcam_state(config_path : str, apply_state_item) -> None:
	content = read_json(config_path) if config_path else None
	settings = content.get('settings') if isinstance(content, dict) else None

	if isinstance(settings, dict):
		for key in WEBCAM_STATE_KEYS:
			if key in settings:
				state_value = settings.get(key)
				if key in WEBCAM_STATE_NORMALIZERS:
					state_value = WEBCAM_STATE_NORMALIZERS.get(key)(state_value) if isinstance(state_value, list) else None
					if state_value is None:
						logger.warn('webcam setting ' + key + ' is malformed and was ignored', __name__)
						continue
				apply_state_item(key, state_value)


def create_webcam_config(webcam_options : Dict[str, Any], settings : Dict[str, Any]) -> Dict[str, Any]:
	content : Dict[str, Any] = { 'settings': settings }

	for config_key in DEFAULT_WEBCAM_CONFIG:
		content[config_key] = webcam_options.get(config_key, DEFAULT_WEBCAM_CONFIG.get(config_key))
		if config_key in WEBCAM_CONFIG_OPTIONS:
			content[config_key + '_options'] = WEBCAM_CONFIG_OPTIONS.get(config_key)

	return content


# A face name reaches the config file, the dropdown and the state key, so it is reduced to the
# characters all three handle rather than carrying whatever the file system allowed
def sanitize_source_face_name(file_name : str) -> str:
	face_name = ''.join(character if character.isalnum() or character in [ '-', '_' ] else '-' for character in file_name)

	while '--' in face_name:
		face_name = face_name.replace('--', '-')

	return face_name.strip('-')


# Two files can sanitize to the same name, and a name is the key a face is selected by, so a clash
# is suffixed rather than allowed to overwrite the earlier face
def resolve_source_face_name(file_path : str, source_faces : Dict[str, List[str]]) -> Optional[str]:
	face_name = sanitize_source_face_name(os.path.splitext(os.path.basename(file_path))[0])

	if not face_name:
		return None
	unique_face_name = face_name
	name_index = 2

	while unique_face_name in source_faces:
		unique_face_name = face_name + '-' + str(name_index)
		name_index += 1

	return unique_face_name


# Each image in the directory becomes its own selectable face named after the file, so dropping a
# photo in is the whole workflow; is_image applies the one image whitelist this project already has
def resolve_source_face_directory(directory_path : Optional[str]) -> Dict[str, List[str]]:
	source_faces : Dict[str, List[str]] = {}

	if not directory_path:
		return source_faces

	for file_path in resolve_file_paths(directory_path):
		if is_image(file_path):
			face_name = resolve_source_face_name(file_path, source_faces)
			if face_name:
				source_faces[face_name] = [ file_path ]

	if not source_faces:
		logger.warn('source face directory ' + directory_path + ' holds no usable image', __name__)

	return source_faces


def format_webcam_config(webcam_options : Dict[str, Any], settings : Dict[str, Any]) -> Optional[str]:
	try:
		return format_json(create_webcam_config(webcam_options, settings))
	except (TypeError, ValueError) as exception:
		logger.error('webcam config could not be generated: ' + str(exception), __name__)

	return None


# load_webcam_config is cached, so its dict is shared by every caller; anything that stores the face
# groups elsewhere takes a copy instead of a reference into that cache
def get_source_faces(webcam_config : Dict[str, Any]) -> Dict[str, List[str]]:
	return deepcopy(webcam_config.get('webcam_source_faces') or {})


# Uploads accumulate rather than replace: the browser widget hands over whatever it currently holds,
# and a face already accumulated under the same path keeps its name instead of being added twice
def append_source_face_uploads(source_face_uploads : Dict[str, List[str]], file_paths : List[str]) -> Dict[str, List[str]]:
	appended_source_face_uploads = deepcopy(source_face_uploads or {})
	uploaded_file_paths = [ source_path for source_paths in appended_source_face_uploads.values() for source_path in source_paths ]

	for file_path in file_paths:
		if is_image(file_path) and file_path not in uploaded_file_paths:
			face_name = resolve_source_face_name(file_path, appended_source_face_uploads)
			if face_name:
				appended_source_face_uploads[face_name] = [ file_path ]

	return appended_source_face_uploads
