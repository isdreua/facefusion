from typing import Any, List, Optional, Tuple

import gradio

from facefusion import state_manager, translator
from facefusion.camera_manager import detect_local_camera_ids
from facefusion.filesystem import is_image
from facefusion.common_helper import get_first
from facefusion.uis import choices as uis_choices
from facefusion.streamer import apply_stream_source_paths, resolve_source_face_groups
from facefusion.types import WebcamMode
from facefusion.uis.core import get_ui_component, register_ui_component
from facefusion.webcam_config import DEFAULT_SOURCE_FACE_NAME, NO_SOURCE_FACE_NAME, WEBCAM_BYPASSED_PROCESSORS, WEBCAM_CAMERA_BACKENDS, WEBCAM_CONTENT_ANALYSIS_INTERVALS, WEBCAM_CROP_SIZES, WEBCAM_FRAME_GENERATION_MODES, WEBCAM_FRAME_SKIPPING_MODES, WEBCAM_INLINE_PREVIEW_RESOLUTIONS, WEBCAM_OUTPUT_RESOLUTIONS, WEBCAM_PERFORMANCE_OVERLAYS, WEBCAM_STATE_KEYS, WEBCAM_FACE_PREVIEW_WINDOWS, WEBCAM_WINDOW_DISPLAYS, WEBCAM_WINDOW_RESOLUTIONS, format_webcam_config, normalize_webcam_crop_size, normalize_webcam_resolution, get_source_faces, load_webcam_config, resolve_source_face_directory
from facefusion.webcam_crop import WEBCAM_CROP_ZOOM_RANGE, WEBCAM_CROP_ZOOM_STEP, coerce_webcam_crop_offset, fit_webcam_crop_box, format_webcam_crop_size, resolve_webcam_crop_box, resolve_webcam_crop_zoom, zoom_webcam_crop_box
from facefusion.window_output import detect_window_displays, has_window_output, log_window_output_requirement, move_raw_camera_view, move_shared_mirror_window, move_shared_window_stream, set_camera_window_fullscreen, set_shared_control_window, set_shared_mirror_fullscreen, set_shared_mirror_window, set_shared_window_fullscreen, set_shared_window_hidden, set_shared_window_resolution

WEBCAM_DEVICE_ID_DROPDOWN : Optional[gradio.Dropdown] = None
# The camera choices the dropdown was last given, so the camera sync can add one it lacks
LOCAL_CAMERA_IDS : List[int] = []
WEBCAM_MODE_RADIO : Optional[gradio.Radio] = None
WEBCAM_RESOLUTION_DROPDOWN : Optional[gradio.Dropdown] = None
WEBCAM_FPS_SLIDER : Optional[gradio.Slider] = None
WEBCAM_PERFORMANCE_OVERLAY_RADIO : Optional[gradio.Radio] = None
WEBCAM_FRAME_SKIPPING_RADIO : Optional[gradio.Radio] = None
WEBCAM_FRAME_GENERATION_RADIO : Optional[gradio.Radio] = None
WEBCAM_CONTENT_ANALYSIS_INTERVAL_SLIDER : Optional[gradio.Slider] = None
WEBCAM_BYPASSED_PROCESSORS_CHECKBOX_GROUP : Optional[gradio.CheckboxGroup] = None
WEBCAM_INLINE_PREVIEW_RESOLUTION_DROPDOWN : Optional[gradio.Dropdown] = None
WEBCAM_EXECUTION_THREAD_COUNT_SLIDER : Optional[gradio.Slider] = None
WEBCAM_FACE_ENHANCER_WORKER_COUNT_SLIDER : Optional[gradio.Slider] = None
WEBCAM_CAMERA_BACKEND_DROPDOWN : Optional[gradio.Dropdown] = None
WEBCAM_OUTPUT_RESOLUTION_DROPDOWN : Optional[gradio.Dropdown] = None
WEBCAM_CROP_SIZE_DROPDOWN : Optional[gradio.Dropdown] = None
WEBCAM_CROP_ZOOM_SLIDER : Optional[gradio.Slider] = None
WEBCAM_CROP_OFFSET_X_NUMBER : Optional[gradio.Number] = None
WEBCAM_CROP_OFFSET_Y_NUMBER : Optional[gradio.Number] = None
WEBCAM_CROP_UPSCALE_CHECKBOX : Optional[gradio.Checkbox] = None
WEBCAM_WINDOW_FULLSCREEN_CHECKBOX : Optional[gradio.Checkbox] = None
WEBCAM_CONTROL_WINDOW_CHECKBOX : Optional[gradio.Checkbox] = None
WEBCAM_MIRROR_WINDOW_CHECKBOX : Optional[gradio.Checkbox] = None
WEBCAM_MIRROR_WINDOW_FULLSCREEN_CHECKBOX : Optional[gradio.Checkbox] = None
WEBCAM_MIRROR_WINDOW_DISPLAY_DROPDOWN : Optional[gradio.Dropdown] = None
WEBCAM_FACE_PREVIEW_WINDOW_DROPDOWN : Optional[gradio.Dropdown] = None
WEBCAM_WINDOW_HIDDEN_CHECKBOX : Optional[gradio.Checkbox] = None
WEBCAM_WINDOW_HIDDEN_TIMER : Optional[gradio.Timer] = None
WEBCAM_WINDOW_DISPLAY_DROPDOWN : Optional[gradio.Dropdown] = None
WEBCAM_WINDOW_RESOLUTION_RADIO : Optional[gradio.Radio] = None
WEBCAM_WINDOW_HIGH_DPI_CHECKBOX : Optional[gradio.Checkbox] = None
WEBCAM_RAW_WINDOW_CHECKBOX : Optional[gradio.Checkbox] = None
WEBCAM_RAW_WINDOW_FULLSCREEN_CHECKBOX : Optional[gradio.Checkbox] = None
WEBCAM_RAW_WINDOW_DISPLAY_DROPDOWN : Optional[gradio.Dropdown] = None
WEBCAM_WINDOW_HINT_MARKDOWN : Optional[gradio.Markdown] = None
SOURCE_FACE_SELECTED_MARKER = '\u25cf '
WEBCAM_SOURCE_FACE_GALLERY : Optional[gradio.Gallery] = None
WEBCAM_SOURCE_FACE_CLEAR_BUTTON : Optional[gradio.Button] = None
WEBCAM_GENERATE_CONFIG_BUTTON : Optional[gradio.Button] = None
WEBCAM_GENERATE_CONFIG_TEXTBOX : Optional[gradio.Textbox] = None


def render() -> None:
	global WEBCAM_DEVICE_ID_DROPDOWN
	global WEBCAM_MODE_RADIO
	global WEBCAM_RESOLUTION_DROPDOWN
	global WEBCAM_FPS_SLIDER
	global WEBCAM_PERFORMANCE_OVERLAY_RADIO
	global WEBCAM_FRAME_SKIPPING_RADIO
	global WEBCAM_FRAME_GENERATION_RADIO
	global WEBCAM_CONTENT_ANALYSIS_INTERVAL_SLIDER
	global WEBCAM_BYPASSED_PROCESSORS_CHECKBOX_GROUP
	global WEBCAM_INLINE_PREVIEW_RESOLUTION_DROPDOWN
	global WEBCAM_EXECUTION_THREAD_COUNT_SLIDER
	global WEBCAM_FACE_ENHANCER_WORKER_COUNT_SLIDER
	global WEBCAM_CAMERA_BACKEND_DROPDOWN
	global WEBCAM_OUTPUT_RESOLUTION_DROPDOWN
	global WEBCAM_CROP_SIZE_DROPDOWN
	global WEBCAM_CROP_ZOOM_SLIDER
	global WEBCAM_CROP_OFFSET_X_NUMBER
	global WEBCAM_CROP_OFFSET_Y_NUMBER
	global WEBCAM_CROP_UPSCALE_CHECKBOX
	global WEBCAM_WINDOW_FULLSCREEN_CHECKBOX
	global WEBCAM_CONTROL_WINDOW_CHECKBOX
	global WEBCAM_MIRROR_WINDOW_CHECKBOX
	global WEBCAM_MIRROR_WINDOW_FULLSCREEN_CHECKBOX
	global WEBCAM_MIRROR_WINDOW_DISPLAY_DROPDOWN
	global WEBCAM_FACE_PREVIEW_WINDOW_DROPDOWN
	global WEBCAM_WINDOW_HIDDEN_CHECKBOX
	global WEBCAM_WINDOW_HIDDEN_TIMER
	global WEBCAM_WINDOW_DISPLAY_DROPDOWN
	global WEBCAM_WINDOW_RESOLUTION_RADIO
	global WEBCAM_WINDOW_HIGH_DPI_CHECKBOX
	global WEBCAM_RAW_WINDOW_CHECKBOX
	global WEBCAM_RAW_WINDOW_FULLSCREEN_CHECKBOX
	global WEBCAM_RAW_WINDOW_DISPLAY_DROPDOWN
	global WEBCAM_WINDOW_HINT_MARKDOWN
	global WEBCAM_SOURCE_FACE_GALLERY
	global WEBCAM_SOURCE_FACE_CLEAR_BUTTON
	global WEBCAM_GENERATE_CONFIG_BUTTON
	global WEBCAM_GENERATE_CONFIG_TEXTBOX

	webcam_config = load_webcam_config(state_manager.get_item('webcam_config'))
	global LOCAL_CAMERA_IDS

	local_camera_ids = detect_local_camera_ids(0, 10, webcam_config.get('webcam_camera_backend')) or [ 'none' ] #type:ignore[list-item]
	LOCAL_CAMERA_IDS = list(local_camera_ids)
	webcam_device_id = webcam_config.get('device_id')
	if webcam_device_id not in local_camera_ids:
		webcam_device_id = get_first(local_camera_ids)
	source_face_groups = get_source_faces(webcam_config)
	source_face_name = webcam_config.get('webcam_source_face') or get_first(list(source_face_groups)) or DEFAULT_SOURCE_FACE_NAME
	state_manager.init_item('source_face_groups', source_face_groups)
	state_manager.init_item('source_face_uploads', {})
	state_manager.init_item('source_face_groups_version', 0)
	state_manager.init_item('source_face_name', source_face_name)
	apply_stream_source_paths()
	state_manager.init_item('webcam_frame_skipping', webcam_config.get('frame_skipping'))
	state_manager.init_item('webcam_content_analysis_interval', webcam_config.get('content_analysis_interval'))
	state_manager.init_item('webcam_bypassed_processors', resolve_bypassed_processors(webcam_config.get('bypassed_processors'), state_manager.get_item('processors')))
	state_manager.init_item('webcam_performance_overlay', webcam_config.get('performance_overlay'))
	state_manager.init_item('webcam_stream_bypass', False)
	state_manager.init_item('webcam_window_fullscreen', webcam_config.get('webcam_window_fullscreen'))
	state_manager.init_item('webcam_window_display', webcam_config.get('webcam_window_display'))
	state_manager.init_item('webcam_window_resolution', webcam_config.get('webcam_window_resolution'))
	state_manager.init_item('webcam_window_high_dpi', webcam_config.get('webcam_window_high_dpi'))
	state_manager.init_item('webcam_control_window', webcam_config.get('webcam_control_window'))
	state_manager.init_item('webcam_mirror_window', webcam_config.get('webcam_mirror_window'))
	state_manager.init_item('webcam_mirror_window_fullscreen', webcam_config.get('webcam_mirror_window_fullscreen'))
	state_manager.init_item('webcam_mirror_window_display', webcam_config.get('webcam_mirror_window_display'))
	state_manager.init_item('webcam_face_preview_window', webcam_config.get('webcam_face_preview_window'))
	state_manager.init_item('webcam_blackout_overlay', webcam_config.get('webcam_blackout_overlay'))
	state_manager.init_item('webcam_window_hidden', False)
	state_manager.init_item('webcam_raw_window', webcam_config.get('webcam_raw_window'))
	state_manager.init_item('webcam_raw_window_fullscreen', webcam_config.get('webcam_raw_window_fullscreen'))
	state_manager.init_item('webcam_raw_window_display', webcam_config.get('webcam_raw_window_display'))
	state_manager.init_item('webcam_frame_generation', webcam_config.get('webcam_frame_generation'))
	state_manager.init_item('webcam_face_enhancer_worker_count', webcam_config.get('webcam_face_enhancer_worker_count'))
	state_manager.init_item('webcam_crop_size', webcam_config.get('webcam_crop_size'))
	state_manager.init_item('webcam_crop_offset_x', webcam_config.get('webcam_crop_offset_x'))
	state_manager.init_item('webcam_crop_offset_y', webcam_config.get('webcam_crop_offset_y'))
	state_manager.init_item('webcam_crop_upscale', webcam_config.get('webcam_crop_upscale'))
	WEBCAM_DEVICE_ID_DROPDOWN = gradio.Dropdown(
		value = webcam_device_id,
		label = translator.get('uis.webcam_device_id_dropdown'),
		choices = local_camera_ids
	)
	# gradio cannot gray out one choice of a radio, so an unavailable window is removed from the
	# choices and explained underneath instead of being offered and then refused on start
	webcam_modes, webcam_mode = resolve_webcam_modes(webcam_config.get('mode'))
	WEBCAM_MODE_RADIO = gradio.Radio(
		label = translator.get('uis.webcam_mode_radio'),
		choices = webcam_modes,
		value = webcam_mode
	)
	# Read from state rather than passed to start(), which keeps it off start()'s signature; a change
	# also switches an open output window in place (update_window_fullscreen)
	WEBCAM_WINDOW_FULLSCREEN_CHECKBOX = gradio.Checkbox(
		label = translator.get('uis.webcam_window_fullscreen_checkbox'),
		value = webcam_config.get('webcam_window_fullscreen'),
		visible = has_window_output()
	)
	# The displays attached now, counted by a short lived window process. Probed again on every page
	# load and whenever a display dropdown is opened (refresh_window_displays), so a display plugged
	# in or set to another resolution later shows as it is rather than as it was at startup
	window_displays = detect_window_displays() if has_window_output() else None
	WEBCAM_WINDOW_DISPLAY_DROPDOWN = gradio.Dropdown(
		label = translator.get('uis.webcam_window_display_dropdown'),
		choices = resolve_window_display_choices(window_displays, state_manager.get_item('webcam_window_display')),
		value = state_manager.get_item('webcam_window_display'),
		visible = has_window_output()
	)
	# native draws at the display's real pixels; output forces the window to the output resolution,
	# pixel for pixel, fullscreen in a display mode of that size. Applied to an open window in place
	WEBCAM_WINDOW_RESOLUTION_RADIO = gradio.Radio(
		label = translator.get('uis.webcam_window_resolution_radio'),
		choices = WEBCAM_WINDOW_RESOLUTIONS,
		value = state_manager.get_item('webcam_window_resolution'),
		visible = has_window_output()
	)
	# Draws the output window at the display's real pixels on a scaled desktop. Off by default: on a
	# 4K display that is nine times the pixels of a 720p desktop, drawn on the gpu the processors use.
	# SDL fixes it when a window is created, so it applies when the window next opens (a stop and
	# start, or a change of output size)
	WEBCAM_WINDOW_HIGH_DPI_CHECKBOX = gradio.Checkbox(
		label = translator.get('uis.webcam_window_high_dpi_checkbox'),
		value = state_manager.get_item('webcam_window_high_dpi'),
		visible = has_window_output()
	)
	# A second window for watching and steering the stream on a working display while the output
	# window is captured or fullscreen elsewhere. It always shows the whole overlay and the face switch
	# display, marking what the output leaves out. Opened and closed with the output window, and at
	# once on a change (update_control_window)
	WEBCAM_CONTROL_WINDOW_CHECKBOX = gradio.Checkbox(
		label = translator.get('uis.webcam_control_window_checkbox'),
		value = state_manager.get_item('webcam_control_window'),
		visible = has_window_output()
	)
	# A second output window showing the same frames, for another display: a projector, a stage
	# screen, a capture card. It draws from the output window's own shared frames, so it costs the
	# stream no frame copy. Window mode only, since only that has an output window to mirror. Its
	# fullscreen and display are its own and apply to the open mirror in place
	WEBCAM_MIRROR_WINDOW_CHECKBOX = gradio.Checkbox(
		label = translator.get('uis.webcam_mirror_window_checkbox'),
		value = state_manager.get_item('webcam_mirror_window'),
		visible = has_window_output()
	)
	WEBCAM_MIRROR_WINDOW_FULLSCREEN_CHECKBOX = gradio.Checkbox(
		label = translator.get('uis.webcam_mirror_window_fullscreen_checkbox'),
		value = state_manager.get_item('webcam_mirror_window_fullscreen'),
		visible = has_window_output()
	)
	WEBCAM_MIRROR_WINDOW_DISPLAY_DROPDOWN = gradio.Dropdown(
		label = translator.get('uis.webcam_mirror_window_display_dropdown'),
		choices = resolve_window_display_choices(window_displays, state_manager.get_item('webcam_mirror_window_display')),
		value = state_manager.get_item('webcam_mirror_window_display'),
		visible = has_window_output()
	)
	# Which windows show the face picture on a face switch: the control window only, or the output
	# window as well. Read on every frame the window loop handles, so a change applies at the next switch
	WEBCAM_FACE_PREVIEW_WINDOW_DROPDOWN = gradio.Dropdown(
		label = translator.get('uis.webcam_face_preview_window_dropdown'),
		choices = WEBCAM_FACE_PREVIEW_WINDOWS,
		value = state_manager.get_item('webcam_face_preview_window'),
		visible = has_window_output()
	)
	# Hides the open output window and shows it again, the same window, with or without a stream. Shows
	# what H and J did too: the page asks every half second, since the server cannot push to it
	WEBCAM_WINDOW_HIDDEN_CHECKBOX = gradio.Checkbox(
		label = translator.get('uis.webcam_window_hidden_checkbox'),
		value = bool(state_manager.get_item('webcam_window_hidden')),
		visible = has_window_output()
	)
	if has_window_output():
		WEBCAM_WINDOW_HIDDEN_TIMER = gradio.Timer(0.5)
	# Works next to every output mode, not just the window one, so it is not tied to the mode radio.
	# Opens the camera window at once and keeps it while ticked (webcam.update_camera_window)
	WEBCAM_RAW_WINDOW_CHECKBOX = gradio.Checkbox(
		label = translator.get('uis.webcam_raw_window_checkbox'),
		value = state_manager.get_item('webcam_raw_window'),
		visible = has_window_output()
	)
	# The camera window has its own fullscreen and display, so the two windows can sit fullscreen on
	# different displays. A change reopens or moves an idle camera window; a running stream keeps its own
	WEBCAM_RAW_WINDOW_FULLSCREEN_CHECKBOX = gradio.Checkbox(
		label = translator.get('uis.webcam_raw_window_fullscreen_checkbox'),
		value = state_manager.get_item('webcam_raw_window_fullscreen'),
		visible = has_window_output()
	)
	WEBCAM_RAW_WINDOW_DISPLAY_DROPDOWN = gradio.Dropdown(
		label = translator.get('uis.webcam_raw_window_display_dropdown'),
		choices = resolve_window_display_choices(window_displays, state_manager.get_item('webcam_raw_window_display')),
		value = state_manager.get_item('webcam_raw_window_display'),
		visible = has_window_output()
	)
	WEBCAM_WINDOW_HINT_MARKDOWN = gradio.Markdown(
		value = translator.get('uis.webcam_window_hint_markdown'),
		visible = not has_window_output()
	)
	# Typed values are allowed so a camera mode outside the presets can be asked for; what is typed is
	# normalized or refused on change, since unpack_resolution would otherwise fail on start
	WEBCAM_RESOLUTION_DROPDOWN = gradio.Dropdown(
		label = translator.get('uis.webcam_resolution_dropdown'),
		choices = uis_choices.webcam_resolutions,
		value = webcam_config.get('resolution'),
		allow_custom_value = True
	)
	# The part of the camera picture the stream works on, in pixels of the capture resolution. Typed sizes
	# are allowed like the resolution's, and a box that does not fit the capture is moved back inside on
	# change (update_webcam_crop). The zoom writes the same fields, keeping the crop's centre. Read from
	# the state by the scheduler on every frame, so a running stream follows the offsets at once, and
	# the size too while upscaling, since only then does the output size stay the same
	WEBCAM_CROP_SIZE_DROPDOWN = gradio.Dropdown(
		label = translator.get('uis.webcam_crop_size_dropdown'),
		choices = WEBCAM_CROP_SIZES,
		value = state_manager.get_item('webcam_crop_size'),
		allow_custom_value = True
	)
	WEBCAM_CROP_ZOOM_SLIDER = gradio.Slider(
		label = translator.get('uis.webcam_crop_zoom_slider'),
		value = resolve_crop_zoom(webcam_config.get('resolution')),
		step = WEBCAM_CROP_ZOOM_STEP,
		minimum = WEBCAM_CROP_ZOOM_RANGE[0],
		maximum = WEBCAM_CROP_ZOOM_RANGE[1]
	)
	with gradio.Row():
		WEBCAM_CROP_OFFSET_X_NUMBER = gradio.Number(
			label = translator.get('uis.webcam_crop_offset_x_number'),
			value = state_manager.get_item('webcam_crop_offset_x'),
			precision = 0,
			step = 1
		)
		WEBCAM_CROP_OFFSET_Y_NUMBER = gradio.Number(
			label = translator.get('uis.webcam_crop_offset_y_number'),
			value = state_manager.get_item('webcam_crop_offset_y'),
			precision = 0,
			step = 1
		)
	WEBCAM_CROP_UPSCALE_CHECKBOX = gradio.Checkbox(
		label = translator.get('uis.webcam_crop_upscale_checkbox'),
		value = state_manager.get_item('webcam_crop_upscale')
	)
	WEBCAM_FPS_SLIDER = gradio.Slider(
		label = translator.get('uis.webcam_fps_slider'),
		value = webcam_config.get('fps'),
		step = 1,
		minimum = 1,
		maximum = 30
	)
	WEBCAM_PERFORMANCE_OVERLAY_RADIO = gradio.Radio(
		label = translator.get('uis.webcam_performance_overlay_radio'),
		choices = WEBCAM_PERFORMANCE_OVERLAYS,
		value = webcam_config.get('performance_overlay')
	)
	WEBCAM_FRAME_SKIPPING_RADIO = gradio.Radio(
		label = translator.get('uis.webcam_frame_skipping_radio'),
		choices = WEBCAM_FRAME_SKIPPING_MODES,
		value = webcam_config.get('frame_skipping')
	)
	# Read from state like the fullscreen checkbox, so it stays off start()'s signature. The quality
	# applies to the running stream, while turning it on or off takes effect on the next start because
	# the output rate is fixed when the transport opens
	WEBCAM_FRAME_GENERATION_RADIO = gradio.Radio(
		label = translator.get('uis.webcam_frame_generation_radio'),
		choices = WEBCAM_FRAME_GENERATION_MODES,
		value = webcam_config.get('webcam_frame_generation')
	)
	WEBCAM_CONTENT_ANALYSIS_INTERVAL_SLIDER = gradio.Slider(
		label = translator.get('uis.webcam_content_analysis_interval_slider'),
		value = webcam_config.get('content_analysis_interval'),
		step = 1,
		minimum = min(WEBCAM_CONTENT_ANALYSIS_INTERVALS),
		maximum = max(WEBCAM_CONTENT_ANALYSIS_INTERVALS)
	)
	WEBCAM_BYPASSED_PROCESSORS_CHECKBOX_GROUP = gradio.CheckboxGroup(
		label = translator.get('uis.webcam_bypassed_processors_checkbox_group'),
		choices = state_manager.get_item('processors'),
		value = state_manager.get_item('webcam_bypassed_processors')
	)
	WEBCAM_INLINE_PREVIEW_RESOLUTION_DROPDOWN = gradio.Dropdown(
		label = translator.get('uis.webcam_inline_preview_resolution_dropdown'),
		choices = WEBCAM_INLINE_PREVIEW_RESOLUTIONS,
		value = webcam_config.get('webcam_inline_preview_resolution')
	)
	WEBCAM_EXECUTION_THREAD_COUNT_SLIDER = gradio.Slider(
		label = translator.get('uis.webcam_execution_thread_count_slider'),
		value = webcam_config.get('webcam_execution_thread_count'),
		step = 1,
		minimum = 1,
		maximum = 8
	)
	WEBCAM_FACE_ENHANCER_WORKER_COUNT_SLIDER = gradio.Slider(
		label = translator.get('uis.webcam_face_enhancer_worker_count_slider'),
		value = state_manager.get_item('webcam_face_enhancer_worker_count'),
		step = 1,
		minimum = 0,
		maximum = 8
	)
	WEBCAM_CAMERA_BACKEND_DROPDOWN = gradio.Dropdown(
		label = translator.get('uis.webcam_camera_backend_dropdown'),
		choices = WEBCAM_CAMERA_BACKENDS,
		value = webcam_config.get('webcam_camera_backend')
	)
	WEBCAM_OUTPUT_RESOLUTION_DROPDOWN = gradio.Dropdown(
		label = translator.get('uis.webcam_output_resolution_dropdown'),
		choices = WEBCAM_OUTPUT_RESOLUTIONS,
		value = webcam_config.get('webcam_output_resolution')
	)
	source_face_name, source_face_names = resolve_source_face_selection()
	WEBCAM_SOURCE_FACE_GALLERY = gradio.Gallery(
		label = resolve_source_face_label(source_face_name, source_face_names),
		value = create_source_face_items(source_face_name),
		columns = 6,
		height = 140,
		object_fit = 'cover',
		allow_preview = False,
		selected_index = source_face_names.index(source_face_name) if source_face_name in source_face_names else None
	)
	WEBCAM_SOURCE_FACE_CLEAR_BUTTON = gradio.Button(
		value = translator.get('uis.webcam_source_face_clear_button'),
		size = 'sm'
	)
	WEBCAM_GENERATE_CONFIG_BUTTON = gradio.Button(
		value = translator.get('uis.webcam_generate_config_button'),
		size = 'sm'
	)
	WEBCAM_GENERATE_CONFIG_TEXTBOX = gradio.Textbox(
		label = translator.get('uis.webcam_generate_config_textbox'),
		lines = 20,
		max_lines = 20,
		show_copy_button = True,
		interactive = False,
		visible = False
	)
	register_ui_component('webcam_device_id_dropdown', WEBCAM_DEVICE_ID_DROPDOWN)
	register_ui_component('webcam_mode_radio', WEBCAM_MODE_RADIO)
	register_ui_component('webcam_resolution_dropdown', WEBCAM_RESOLUTION_DROPDOWN)
	register_ui_component('webcam_fps_slider', WEBCAM_FPS_SLIDER)
	register_ui_component('webcam_performance_overlay_radio', WEBCAM_PERFORMANCE_OVERLAY_RADIO)
	register_ui_component('webcam_frame_skipping_radio', WEBCAM_FRAME_SKIPPING_RADIO)
	register_ui_component('webcam_frame_generation_radio', WEBCAM_FRAME_GENERATION_RADIO)
	register_ui_component('webcam_content_analysis_interval_slider', WEBCAM_CONTENT_ANALYSIS_INTERVAL_SLIDER)
	register_ui_component('webcam_bypassed_processors_checkbox_group', WEBCAM_BYPASSED_PROCESSORS_CHECKBOX_GROUP)
	register_ui_component('webcam_inline_preview_resolution_dropdown', WEBCAM_INLINE_PREVIEW_RESOLUTION_DROPDOWN)
	register_ui_component('webcam_execution_thread_count_slider', WEBCAM_EXECUTION_THREAD_COUNT_SLIDER)
	register_ui_component('webcam_face_enhancer_worker_count_slider', WEBCAM_FACE_ENHANCER_WORKER_COUNT_SLIDER)
	register_ui_component('webcam_camera_backend_dropdown', WEBCAM_CAMERA_BACKEND_DROPDOWN)
	register_ui_component('webcam_output_resolution_dropdown', WEBCAM_OUTPUT_RESOLUTION_DROPDOWN)
	register_ui_component('webcam_crop_size_dropdown', WEBCAM_CROP_SIZE_DROPDOWN)
	register_ui_component('webcam_crop_zoom_slider', WEBCAM_CROP_ZOOM_SLIDER)
	register_ui_component('webcam_crop_offset_x_number', WEBCAM_CROP_OFFSET_X_NUMBER)
	register_ui_component('webcam_crop_offset_y_number', WEBCAM_CROP_OFFSET_Y_NUMBER)
	register_ui_component('webcam_crop_upscale_checkbox', WEBCAM_CROP_UPSCALE_CHECKBOX)
	register_ui_component('webcam_window_fullscreen_checkbox', WEBCAM_WINDOW_FULLSCREEN_CHECKBOX)
	register_ui_component('webcam_window_display_dropdown', WEBCAM_WINDOW_DISPLAY_DROPDOWN)
	register_ui_component('webcam_window_resolution_radio', WEBCAM_WINDOW_RESOLUTION_RADIO)
	register_ui_component('webcam_window_high_dpi_checkbox', WEBCAM_WINDOW_HIGH_DPI_CHECKBOX)
	register_ui_component('webcam_control_window_checkbox', WEBCAM_CONTROL_WINDOW_CHECKBOX)
	register_ui_component('webcam_mirror_window_checkbox', WEBCAM_MIRROR_WINDOW_CHECKBOX)
	register_ui_component('webcam_mirror_window_fullscreen_checkbox', WEBCAM_MIRROR_WINDOW_FULLSCREEN_CHECKBOX)
	register_ui_component('webcam_mirror_window_display_dropdown', WEBCAM_MIRROR_WINDOW_DISPLAY_DROPDOWN)
	register_ui_component('webcam_face_preview_window_dropdown', WEBCAM_FACE_PREVIEW_WINDOW_DROPDOWN)
	register_ui_component('webcam_window_hidden_checkbox', WEBCAM_WINDOW_HIDDEN_CHECKBOX)
	register_ui_component('webcam_raw_window_checkbox', WEBCAM_RAW_WINDOW_CHECKBOX)
	register_ui_component('webcam_raw_window_fullscreen_checkbox', WEBCAM_RAW_WINDOW_FULLSCREEN_CHECKBOX)
	register_ui_component('webcam_raw_window_display_dropdown', WEBCAM_RAW_WINDOW_DISPLAY_DROPDOWN)
	register_ui_component('webcam_window_hint_markdown', WEBCAM_WINDOW_HINT_MARKDOWN)
	register_ui_component('webcam_source_face_gallery', WEBCAM_SOURCE_FACE_GALLERY)
	register_ui_component('webcam_source_face_clear_button', WEBCAM_SOURCE_FACE_CLEAR_BUTTON)
	register_ui_component('webcam_generate_config_button', WEBCAM_GENERATE_CONFIG_BUTTON)


def listen() -> None:
	if WEBCAM_PERFORMANCE_OVERLAY_RADIO:
		WEBCAM_PERFORMANCE_OVERLAY_RADIO.change(update_performance_overlay, inputs = WEBCAM_PERFORMANCE_OVERLAY_RADIO)
	if WEBCAM_FRAME_SKIPPING_RADIO:
		WEBCAM_FRAME_SKIPPING_RADIO.change(update_frame_skipping, inputs = WEBCAM_FRAME_SKIPPING_RADIO)
	if WEBCAM_RESOLUTION_DROPDOWN:
		WEBCAM_RESOLUTION_DROPDOWN.change(update_webcam_resolution, inputs = WEBCAM_RESOLUTION_DROPDOWN, outputs = WEBCAM_RESOLUTION_DROPDOWN)
	if WEBCAM_FRAME_GENERATION_RADIO:
		WEBCAM_FRAME_GENERATION_RADIO.change(update_frame_generation, inputs = WEBCAM_FRAME_GENERATION_RADIO)
	webcam_crop_components = [ WEBCAM_RESOLUTION_DROPDOWN, WEBCAM_CROP_SIZE_DROPDOWN, WEBCAM_CROP_OFFSET_X_NUMBER, WEBCAM_CROP_OFFSET_Y_NUMBER, WEBCAM_CROP_ZOOM_SLIDER ]
	if all(webcam_crop_components):
		# The capture resolution is in the list because a box that fitted the old one may not fit the new
		for webcam_crop_component in webcam_crop_components[:4]:
			webcam_crop_component.change(update_webcam_crop, inputs = webcam_crop_components, outputs = webcam_crop_components[1:])
		# release rather than change: once per drag, so a crop left at its own size does not reopen the
		# output window at every step on the way
		WEBCAM_CROP_ZOOM_SLIDER.release(zoom_webcam_crop, inputs = webcam_crop_components, outputs = webcam_crop_components[1:4])
	if WEBCAM_CROP_UPSCALE_CHECKBOX:
		WEBCAM_CROP_UPSCALE_CHECKBOX.change(update_webcam_crop_upscale, inputs = WEBCAM_CROP_UPSCALE_CHECKBOX)
	if WEBCAM_FACE_ENHANCER_WORKER_COUNT_SLIDER:
		WEBCAM_FACE_ENHANCER_WORKER_COUNT_SLIDER.change(update_face_enhancer_worker_count, inputs = WEBCAM_FACE_ENHANCER_WORKER_COUNT_SLIDER)
	if WEBCAM_CONTENT_ANALYSIS_INTERVAL_SLIDER:
		WEBCAM_CONTENT_ANALYSIS_INTERVAL_SLIDER.change(update_content_analysis_interval, inputs = WEBCAM_CONTENT_ANALYSIS_INTERVAL_SLIDER)
	# input, not change, for the same reason as the hidden checkbox below: W in the window rewrites the
	# list, the timer shows it here, and a change listener would write that shown value back over a
	# second W press. remote_update_bypassed_processors writes the state itself, so it needs no listener
	if WEBCAM_BYPASSED_PROCESSORS_CHECKBOX_GROUP:
		WEBCAM_BYPASSED_PROCESSORS_CHECKBOX_GROUP.input(update_bypassed_processors, inputs = WEBCAM_BYPASSED_PROCESSORS_CHECKBOX_GROUP)
		if WEBCAM_WINDOW_HIDDEN_TIMER:
			WEBCAM_WINDOW_HIDDEN_TIMER.tick(sync_bypassed_processors_checkbox_group, inputs = WEBCAM_BYPASSED_PROCESSORS_CHECKBOX_GROUP, outputs = WEBCAM_BYPASSED_PROCESSORS_CHECKBOX_GROUP)
		processors_checkbox_group = get_ui_component('processors_checkbox_group')
		if processors_checkbox_group:
			processors_checkbox_group.change(remote_update_bypassed_processors, inputs = processors_checkbox_group, outputs = WEBCAM_BYPASSED_PROCESSORS_CHECKBOX_GROUP)
	if WEBCAM_WINDOW_FULLSCREEN_CHECKBOX:
		WEBCAM_WINDOW_FULLSCREEN_CHECKBOX.change(update_window_fullscreen, inputs = WEBCAM_WINDOW_FULLSCREEN_CHECKBOX)
	if WEBCAM_WINDOW_DISPLAY_DROPDOWN:
		WEBCAM_WINDOW_DISPLAY_DROPDOWN.change(update_window_display, inputs = WEBCAM_WINDOW_DISPLAY_DROPDOWN)
		WEBCAM_WINDOW_DISPLAY_DROPDOWN.focus(refresh_window_display, outputs = WEBCAM_WINDOW_DISPLAY_DROPDOWN)
	if WEBCAM_WINDOW_RESOLUTION_RADIO:
		WEBCAM_WINDOW_RESOLUTION_RADIO.change(update_window_resolution, inputs = WEBCAM_WINDOW_RESOLUTION_RADIO)
	if WEBCAM_WINDOW_HIGH_DPI_CHECKBOX:
		WEBCAM_WINDOW_HIGH_DPI_CHECKBOX.change(update_window_high_dpi, inputs = WEBCAM_WINDOW_HIGH_DPI_CHECKBOX)
	if WEBCAM_CONTROL_WINDOW_CHECKBOX:
		WEBCAM_CONTROL_WINDOW_CHECKBOX.change(update_control_window, inputs = WEBCAM_CONTROL_WINDOW_CHECKBOX)
	if WEBCAM_MIRROR_WINDOW_CHECKBOX:
		WEBCAM_MIRROR_WINDOW_CHECKBOX.change(update_mirror_window, inputs = WEBCAM_MIRROR_WINDOW_CHECKBOX)
	if WEBCAM_MIRROR_WINDOW_FULLSCREEN_CHECKBOX:
		WEBCAM_MIRROR_WINDOW_FULLSCREEN_CHECKBOX.change(update_mirror_window_fullscreen, inputs = WEBCAM_MIRROR_WINDOW_FULLSCREEN_CHECKBOX)
	if WEBCAM_MIRROR_WINDOW_DISPLAY_DROPDOWN:
		WEBCAM_MIRROR_WINDOW_DISPLAY_DROPDOWN.change(update_mirror_window_display, inputs = WEBCAM_MIRROR_WINDOW_DISPLAY_DROPDOWN)
		WEBCAM_MIRROR_WINDOW_DISPLAY_DROPDOWN.focus(refresh_mirror_window_display, outputs = WEBCAM_MIRROR_WINDOW_DISPLAY_DROPDOWN)
	if WEBCAM_FACE_PREVIEW_WINDOW_DROPDOWN:
		WEBCAM_FACE_PREVIEW_WINDOW_DROPDOWN.change(update_face_preview_window, inputs = WEBCAM_FACE_PREVIEW_WINDOW_DROPDOWN)
	# input, not change: only a click writes the state, so the sync setting the box cannot write back
	# a value the keys have already changed again
	if WEBCAM_WINDOW_HIDDEN_CHECKBOX:
		WEBCAM_WINDOW_HIDDEN_CHECKBOX.input(update_window_hidden, inputs = WEBCAM_WINDOW_HIDDEN_CHECKBOX)
		if WEBCAM_WINDOW_HIDDEN_TIMER:
			WEBCAM_WINDOW_HIDDEN_TIMER.tick(sync_window_hidden_checkbox, inputs = WEBCAM_WINDOW_HIDDEN_CHECKBOX, outputs = WEBCAM_WINDOW_HIDDEN_CHECKBOX)
	if WEBCAM_RAW_WINDOW_CHECKBOX:
		WEBCAM_RAW_WINDOW_CHECKBOX.change(update_raw_window, inputs = WEBCAM_RAW_WINDOW_CHECKBOX)
	if WEBCAM_RAW_WINDOW_FULLSCREEN_CHECKBOX:
		WEBCAM_RAW_WINDOW_FULLSCREEN_CHECKBOX.change(update_raw_window_fullscreen, inputs = WEBCAM_RAW_WINDOW_FULLSCREEN_CHECKBOX)
	if WEBCAM_RAW_WINDOW_DISPLAY_DROPDOWN:
		WEBCAM_RAW_WINDOW_DISPLAY_DROPDOWN.change(update_raw_window_display, inputs = WEBCAM_RAW_WINDOW_DISPLAY_DROPDOWN)
		WEBCAM_RAW_WINDOW_DISPLAY_DROPDOWN.focus(refresh_raw_window_display, outputs = WEBCAM_RAW_WINDOW_DISPLAY_DROPDOWN)
	if WEBCAM_GENERATE_CONFIG_BUTTON and WEBCAM_GENERATE_CONFIG_TEXTBOX:
		WEBCAM_GENERATE_CONFIG_BUTTON.click(generate_config, inputs =\
		[
			WEBCAM_DEVICE_ID_DROPDOWN, WEBCAM_MODE_RADIO, WEBCAM_RESOLUTION_DROPDOWN, WEBCAM_FPS_SLIDER,
			WEBCAM_PERFORMANCE_OVERLAY_RADIO, WEBCAM_FRAME_SKIPPING_RADIO, WEBCAM_CONTENT_ANALYSIS_INTERVAL_SLIDER,
			WEBCAM_INLINE_PREVIEW_RESOLUTION_DROPDOWN, WEBCAM_EXECUTION_THREAD_COUNT_SLIDER, WEBCAM_CAMERA_BACKEND_DROPDOWN,
			WEBCAM_OUTPUT_RESOLUTION_DROPDOWN
		], outputs = WEBCAM_GENERATE_CONFIG_TEXTBOX)
	if WEBCAM_SOURCE_FACE_GALLERY:
		WEBCAM_SOURCE_FACE_GALLERY.select(select_source_face, outputs = WEBCAM_SOURCE_FACE_GALLERY)
	if WEBCAM_CAMERA_BACKEND_DROPDOWN and WEBCAM_DEVICE_ID_DROPDOWN:
		WEBCAM_CAMERA_BACKEND_DROPDOWN.change(update_camera_backend, inputs = WEBCAM_CAMERA_BACKEND_DROPDOWN, outputs = WEBCAM_DEVICE_ID_DROPDOWN)


# Switches the open output window in place (on its pinned display) as well as setting it for the next
# one, so the same window stays and a capture bound to it keeps working
def update_window_fullscreen(window_fullscreen : bool) -> None:
	state_manager.set_item('webcam_window_fullscreen', window_fullscreen)
	set_shared_window_fullscreen(bool(window_fullscreen))


def get_local_camera_ids() -> List[int]:
	return LOCAL_CAMERA_IDS


# Moves the open output window at once, fullscreen or not, keeping the same window
def update_window_display(window_display : int) -> None:
	state_manager.set_item('webcam_window_display', int(window_display or 0))
	move_shared_window_stream(int(window_display or 0))


# Resizes the open output window in place as well as setting it for the next one
def update_window_resolution(window_resolution : str) -> None:
	state_manager.set_item('webcam_window_resolution', window_resolution)
	set_shared_window_resolution(window_resolution)


# Read when the output window opens; an open window keeps what it was opened with
def update_window_high_dpi(window_high_dpi : bool) -> None:
	state_manager.set_item('webcam_window_high_dpi', bool(window_high_dpi))


# Every page load probes the displays again, so a page opened after a display change lists it as it
# is now. Registered by the layout inside the blocks context
def listen_load(ui : gradio.Blocks) -> None:
	if WEBCAM_WINDOW_DISPLAY_DROPDOWN and WEBCAM_RAW_WINDOW_DISPLAY_DROPDOWN and WEBCAM_MIRROR_WINDOW_DISPLAY_DROPDOWN and has_window_output():
		ui.load(refresh_window_displays, outputs = [ WEBCAM_WINDOW_DISPLAY_DROPDOWN, WEBCAM_RAW_WINDOW_DISPLAY_DROPDOWN, WEBCAM_MIRROR_WINDOW_DISPLAY_DROPDOWN ])
	# A config's crop is checked against its resolution as the page opens, not only once start refuses it
	webcam_crop_components = [ WEBCAM_RESOLUTION_DROPDOWN, WEBCAM_CROP_SIZE_DROPDOWN, WEBCAM_CROP_OFFSET_X_NUMBER, WEBCAM_CROP_OFFSET_Y_NUMBER, WEBCAM_CROP_ZOOM_SLIDER ]
	if all(webcam_crop_components):
		ui.load(update_webcam_crop, inputs = webcam_crop_components, outputs = webcam_crop_components[1:])


def refresh_window_displays() -> Tuple[gradio.Dropdown, gradio.Dropdown, gradio.Dropdown]:
	window_displays = detect_window_displays()
	return\
	(
		gradio.Dropdown(choices = resolve_window_display_choices(window_displays, state_manager.get_item('webcam_window_display'))),
		gradio.Dropdown(choices = resolve_window_display_choices(window_displays, state_manager.get_item('webcam_raw_window_display'))),
		gradio.Dropdown(choices = resolve_window_display_choices(window_displays, state_manager.get_item('webcam_mirror_window_display')))
	)


def refresh_window_display() -> gradio.Dropdown:
	return gradio.Dropdown(choices = resolve_window_display_choices(detect_window_displays(), state_manager.get_item('webcam_window_display')))


def refresh_raw_window_display() -> gradio.Dropdown:
	return gradio.Dropdown(choices = resolve_window_display_choices(detect_window_displays(), state_manager.get_item('webcam_raw_window_display')))


def refresh_mirror_window_display() -> gradio.Dropdown:
	return gradio.Dropdown(choices = resolve_window_display_choices(detect_window_displays(), state_manager.get_item('webcam_mirror_window_display')))


# Opens or closes the control window beside the open output window; without one open, the next one
# follows it
def update_control_window(control_window : bool) -> None:
	state_manager.set_item('webcam_control_window', bool(control_window))
	set_shared_control_window(bool(control_window))


# Opens or closes the mirror beside the open output window, on its own display and fullscreen setting;
# without an output window open, the next one opens it
def update_mirror_window(mirror_window : bool) -> None:
	state_manager.set_item('webcam_mirror_window', bool(mirror_window))
	set_shared_mirror_window(bool(mirror_window), state_manager.get_item('webcam_mirror_window_display') or 0, bool(state_manager.get_item('webcam_mirror_window_fullscreen')))


def update_mirror_window_fullscreen(mirror_window_fullscreen : bool) -> None:
	state_manager.set_item('webcam_mirror_window_fullscreen', bool(mirror_window_fullscreen))
	set_shared_mirror_fullscreen(bool(mirror_window_fullscreen))


def update_mirror_window_display(mirror_window_display : int) -> None:
	state_manager.set_item('webcam_mirror_window_display', int(mirror_window_display or 0))
	move_shared_mirror_window(int(mirror_window_display or 0))


# Applied to the open window here; a running stream's key thread follows the state as well
def update_window_hidden(window_hidden : bool) -> None:
	state_manager.set_item('webcam_window_hidden', bool(window_hidden))
	set_shared_window_hidden()


def sync_window_hidden_checkbox(window_hidden : bool) -> gradio.Checkbox:
	is_hidden = bool(state_manager.get_item('webcam_window_hidden'))

	if is_hidden == bool(window_hidden):
		if hasattr(gradio, 'skip'):
			return gradio.skip()
		return gradio.Checkbox()
	return gradio.Checkbox(value = is_hidden)


# Read by the window loop on each frame, so it needs nothing but the state
def update_face_preview_window(face_preview_window : str) -> None:
	if face_preview_window in WEBCAM_FACE_PREVIEW_WINDOWS:
		state_manager.set_item('webcam_face_preview_window', face_preview_window)
# The window itself is opened and closed by webcam.update_camera_window on the same change

# Read when a stream starts, so a change takes effect on the next start
def update_raw_window(raw_window : bool) -> None:
	state_manager.set_item('webcam_raw_window', raw_window)


def update_raw_window_fullscreen(raw_window_fullscreen : bool) -> None:
	state_manager.set_item('webcam_raw_window_fullscreen', raw_window_fullscreen)
	set_camera_window_fullscreen(bool(raw_window_fullscreen))


def update_raw_window_display(raw_window_display : int) -> None:
	state_manager.set_item('webcam_raw_window_display', int(raw_window_display or 0))
	move_raw_camera_view(int(raw_window_display or 0))


# One choice per attached display, labelled with its real size so two displays can be told apart and
# a scaled desktop does not pass for a low resolution one: the native resolution, plus the desktop
# size when the desktop is set up smaller or scaled. A configured display that is not attached stays
# selectable, marked as such, so the config value is not silently replaced. When the probe found no
# display, only that is offered: no display numbers are made up that nothing answered for
def resolve_window_display_choices(window_displays : Optional[List[Tuple[int, int, int, int]]], selected_window_display : Optional[int]) -> List[Tuple[str, int]]:
	window_display_choices = [ ('auto', 0) ]

	for window_display, window_display_size in enumerate((window_displays or [])[:max(WEBCAM_WINDOW_DISPLAYS)], start = 1):
		window_display_choices.append((resolve_window_display_label(window_display, window_display_size), window_display))
	if selected_window_display and selected_window_display not in [ choice_value for _, choice_value in window_display_choices ]:
		window_display_choices.append((str(selected_window_display) + ' (not connected)', selected_window_display))
	return window_display_choices


def resolve_window_display_label(window_display : int, window_display_size : Tuple[int, ...]) -> str:
	desktop_width, desktop_height = window_display_size[0], window_display_size[1]
	native_width, native_height = (window_display_size[2], window_display_size[3]) if len(window_display_size) >= 4 else (desktop_width, desktop_height)
	display_label = str(window_display)

	if native_width and native_height:
		display_label += ' (' + str(native_width) + 'x' + str(native_height)
		if desktop_width and desktop_height and (desktop_width, desktop_height) != (native_width, native_height):
			display_label += ', desktop ' + str(desktop_width) + 'x' + str(desktop_height)
		display_label += ')'
	return display_label


def update_performance_overlay(performance_overlay : str) -> None:
	state_manager.set_item('webcam_performance_overlay', performance_overlay)


def update_frame_skipping(frame_skipping : str) -> None:
	state_manager.set_item('webcam_frame_skipping', frame_skipping)


# Rewritten into the WIDTHxHEIGHT form, which fires one more change with a value that already
# normalizes to itself and so settles. A value that cannot be used goes back to the configured one
def update_webcam_resolution(webcam_resolution : str) -> gradio.Dropdown:
	normalized_webcam_resolution = normalize_webcam_resolution(webcam_resolution)

	if normalized_webcam_resolution:
		return gradio.Dropdown(value = normalized_webcam_resolution)
	gradio.Warning(translator.get('uis.webcam_resolution_invalid').format(resolution = webcam_resolution))
	return gradio.Dropdown(value = load_webcam_config(state_manager.get_item('webcam_config')).get('resolution'))


# Keeps the crop fields to a box that can be taken: a size typed wrong goes back to the last good one,
# and a box past an edge of the capture is cut to it and moved back inside, saying so. Writes the state
# itself rather than waiting for the change its own correction fires, so a running stream never reads a
# box out of bounds. A field already right is skipped, so the correction settles after one round
def update_webcam_crop(webcam_resolution : str, crop_size : str, crop_offset_x : Optional[float], crop_offset_y : Optional[float], crop_zoom : float) -> Tuple[gradio.Dropdown, gradio.Number, gradio.Number, gradio.Slider]:
	normalized_crop_size = normalize_webcam_crop_size(crop_size or 'none')

	if not normalized_crop_size:
		gradio.Warning(translator.get('uis.webcam_crop_size_invalid').format(crop_size = crop_size))
		normalized_crop_size = state_manager.get_item('webcam_crop_size') or 'none'
	crop_box = resolve_webcam_crop_box(normalized_crop_size, crop_offset_x, crop_offset_y)
	capture_resolution = resolve_capture_resolution(webcam_resolution)
	if crop_box and capture_resolution:
		fitted_crop_box = fit_webcam_crop_box(capture_resolution, crop_box)
		if fitted_crop_box != crop_box:
			gradio.Warning(translator.get('uis.webcam_crop_out_of_bounds').format(crop_size = format_webcam_crop_size(crop_box), crop_offset_x = crop_box[0], crop_offset_y = crop_box[1], resolution = normalize_webcam_resolution(webcam_resolution), fitted_crop_size = format_webcam_crop_size(fitted_crop_box), fitted_crop_offset_x = fitted_crop_box[0], fitted_crop_offset_y = fitted_crop_box[1]))
		crop_box = fitted_crop_box
	# Without a resolution to check against, a box is still held to offsets from 0
	if crop_box and not capture_resolution:
		crop_box = (max(0, crop_box[0]), max(0, crop_box[1]), crop_box[2], crop_box[3])
	# Without a crop the offsets mean nothing, so they stay as typed, held only to a whole number from 0
	if crop_box:
		normalized_crop_offset_x, normalized_crop_offset_y = crop_box[0], crop_box[1]
	else:
		normalized_crop_offset_x, normalized_crop_offset_y = max(0, coerce_webcam_crop_offset(crop_offset_x)), max(0, coerce_webcam_crop_offset(crop_offset_y))
	normalized_crop_size = format_webcam_crop_size(crop_box) if crop_box else normalized_crop_size

	state_manager.set_item('webcam_crop_size', normalized_crop_size)
	state_manager.set_item('webcam_crop_offset_x', normalized_crop_offset_x)
	state_manager.set_item('webcam_crop_offset_y', normalized_crop_offset_y)
	crop_size_update = gradio.Dropdown(value = normalized_crop_size) if normalized_crop_size != crop_size else skip_component_update(gradio.Dropdown)
	crop_offset_x_update = gradio.Number(value = normalized_crop_offset_x) if crop_offset_x is not None and normalized_crop_offset_x != crop_offset_x else skip_component_update(gradio.Number)
	crop_offset_y_update = gradio.Number(value = normalized_crop_offset_y) if crop_offset_y is not None and normalized_crop_offset_y != crop_offset_y else skip_component_update(gradio.Number)
	crop_zoom_update = skip_component_update(gradio.Slider)
	if capture_resolution and abs(resolve_webcam_crop_zoom(capture_resolution, crop_box) - float(crop_zoom or 0)) > WEBCAM_CROP_ZOOM_STEP / 2:
		crop_zoom_update = gradio.Slider(value = resolve_webcam_crop_zoom(capture_resolution, crop_box))
	return crop_size_update, crop_offset_x_update, crop_offset_y_update, crop_zoom_update


# Replaces the crop with one of the capture's aspect ratio at the zoom, around the centre of the crop
# there was. The fields it sets fire their own change, which finds them in bounds and settles
def zoom_webcam_crop(webcam_resolution : str, crop_size : str, crop_offset_x : Optional[float], crop_offset_y : Optional[float], crop_zoom : float) -> Tuple[gradio.Dropdown, gradio.Number, gradio.Number]:
	capture_resolution = resolve_capture_resolution(webcam_resolution)

	if not capture_resolution:
		return skip_component_update(gradio.Dropdown), skip_component_update(gradio.Number), skip_component_update(gradio.Number)
	crop_box = resolve_webcam_crop_box(normalize_webcam_crop_size(crop_size) or state_manager.get_item('webcam_crop_size'), crop_offset_x, crop_offset_y)
	if crop_box:
		crop_box = fit_webcam_crop_box(capture_resolution, crop_box)
	crop_box = zoom_webcam_crop_box(capture_resolution, crop_zoom, crop_box)
	zoomed_crop_offset_x, zoomed_crop_offset_y = (crop_box[0], crop_box[1]) if crop_box else (0, 0)

	state_manager.set_item('webcam_crop_size', format_webcam_crop_size(crop_box))
	state_manager.set_item('webcam_crop_offset_x', zoomed_crop_offset_x)
	state_manager.set_item('webcam_crop_offset_y', zoomed_crop_offset_y)
	return gradio.Dropdown(value = format_webcam_crop_size(crop_box)), gradio.Number(value = zoomed_crop_offset_x), gradio.Number(value = zoomed_crop_offset_y)


# Fixed when a stream starts, like the output size it decides; the output window follows the change
# through webcam.update_window_output
def update_webcam_crop_upscale(crop_upscale : bool) -> None:
	state_manager.set_item('webcam_crop_upscale', bool(crop_upscale))


def resolve_capture_resolution(webcam_resolution : str) -> Optional[Tuple[int, int]]:
	normalized_webcam_resolution = normalize_webcam_resolution(webcam_resolution)

	if normalized_webcam_resolution:
		capture_width, capture_height = map(int, normalized_webcam_resolution.split('x'))
		return capture_width, capture_height
	return None


def resolve_crop_zoom(webcam_resolution : str) -> float:
	capture_resolution = resolve_capture_resolution(webcam_resolution)
	crop_box = resolve_webcam_crop_box(state_manager.get_item('webcam_crop_size'), state_manager.get_item('webcam_crop_offset_x'), state_manager.get_item('webcam_crop_offset_y'))

	if capture_resolution:
		return resolve_webcam_crop_zoom(capture_resolution, crop_box)
	return WEBCAM_CROP_ZOOM_RANGE[0]


def skip_component_update(component_class : type) -> Any:
	if hasattr(gradio, 'skip'):
		return gradio.skip()
	return component_class()


def update_frame_generation(frame_generation : str) -> None:
	state_manager.set_item('webcam_frame_generation', frame_generation)


# Read by the face enhancer on every checkout, so a change applies to the running stream. Zero copies
# the webcam worker count
def update_face_enhancer_worker_count(face_enhancer_worker_count : float) -> None:
	state_manager.set_item('webcam_face_enhancer_worker_count', int(face_enhancer_worker_count))


# Read per iteration by the capture loop, so a change applies to the running stream
def update_content_analysis_interval(content_analysis_interval : float) -> None:
	state_manager.set_item('webcam_content_analysis_interval', int(content_analysis_interval))


# Only names that are both real processors and in the chain the caller names, so a config written
# with a different processor selection cannot bypass something the chain never runs
def resolve_bypassed_processors(bypassed_processors : Optional[List[str]], processors : Optional[List[str]]) -> List[str]:
	return [ processor for processor in bypassed_processors or [] if processor in WEBCAM_BYPASSED_PROCESSORS and processor in (processors or []) ]


# Read per frame by the capture loop, so a change applies to the running stream without touching
# the inference pools: the model stays on the device and the next frame simply skips it
def update_bypassed_processors(bypassed_processors : List[str]) -> None:
	state_manager.set_item('webcam_bypassed_processors', resolve_bypassed_processors(bypassed_processors, state_manager.get_item('processors')))


# W in the output window writes the list without the page knowing, so the page asks on the window
# timer, like the hidden checkbox. Compared as sets: W appends, so the order can differ from the boxes
def sync_bypassed_processors_checkbox_group(bypassed_processors : List[str]) -> gradio.CheckboxGroup:
	state_bypassed_processors = state_manager.get_item('webcam_bypassed_processors') or []

	if set(state_bypassed_processors) == set(bypassed_processors or []):
		if hasattr(gradio, 'skip'):
			return gradio.skip()
		return gradio.CheckboxGroup()
	return gradio.CheckboxGroup(value = state_bypassed_processors)


# The processor selection is what can be bypassed, so the choices follow it, and a processor that
# leaves the chain drops out of the bypass list with it. The new selection arrives as the event's
# own value rather than being read back from state: processors.update_processors writes that state
# from a separate listener on this same event, and two listeners on one event have no order
def remote_update_bypassed_processors(processors : List[str]) -> gradio.CheckboxGroup:
	bypassed_processors = resolve_bypassed_processors(state_manager.get_item('webcam_bypassed_processors'), processors)

	state_manager.set_item('webcam_bypassed_processors', bypassed_processors)
	return gradio.CheckboxGroup(value = bypassed_processors, choices = processors)


# Faces uploaded through the browser live in a temporary directory that no later run can resolve, so
# only groups loaded from a local config are carried into the generated one. Groups that came from
# the face directory are left out too, since the directory path already reproduces them
def generate_config(webcam_device_id : str, webcam_mode : str, webcam_resolution : str, webcam_fps : float, webcam_performance_overlay : str, webcam_frame_skipping : str, webcam_content_analysis_interval : float, webcam_inline_preview_resolution : str, webcam_execution_thread_count : float, webcam_camera_backend : str, webcam_output_resolution : str) -> gradio.Textbox:
	webcam_config = load_webcam_config(state_manager.get_item('webcam_config'))
	source_face_directory = webcam_config.get('webcam_source_faces_directory')
	directory_source_faces = resolve_source_face_directory(source_face_directory)
	source_face_groups = state_manager.get_item('source_face_groups') or {}
	settings = {}

	for state_key in WEBCAM_STATE_KEYS:
		if state_key == 'source_paths' and state_manager.get_item('source_paths_from_ui'):
			continue
		settings[state_key] = state_manager.get_item(state_key)

	webcam_options =\
	{
		'auto_start': webcam_config.get('auto_start'),
		'device_id': int(webcam_device_id) if str(webcam_device_id).isdigit() else 0,
		'mode': webcam_mode,
		'headless_mode': webcam_config.get('headless_mode'),
		'resolution': normalize_webcam_resolution(webcam_resolution) or webcam_config.get('resolution'),
		'fps': int(webcam_fps),
		'frame_skipping': webcam_frame_skipping,
		'content_analysis_interval': int(webcam_content_analysis_interval),
		'bypassed_processors': state_manager.get_item('webcam_bypassed_processors') or [],
		'performance_overlay': webcam_performance_overlay,
		'webcam_inline_preview_resolution': webcam_inline_preview_resolution,
		'webcam_execution_thread_count': int(webcam_execution_thread_count),
		'webcam_face_enhancer_worker_count': state_manager.get_item('webcam_face_enhancer_worker_count') or 0,
		'webcam_camera_backend': webcam_camera_backend,
		'webcam_output_resolution': webcam_output_resolution,
		'webcam_crop_size': state_manager.get_item('webcam_crop_size') or 'none',
		'webcam_crop_offset_x': int(state_manager.get_item('webcam_crop_offset_x') or 0),
		'webcam_crop_offset_y': int(state_manager.get_item('webcam_crop_offset_y') or 0),
		'webcam_crop_upscale': bool(state_manager.get_item('webcam_crop_upscale')),
		'webcam_window_fullscreen': bool(state_manager.get_item('webcam_window_fullscreen')),
		'webcam_window_display': int(state_manager.get_item('webcam_window_display') or 0),
		'webcam_window_resolution': state_manager.get_item('webcam_window_resolution') or 'native',
		'webcam_window_high_dpi': bool(state_manager.get_item('webcam_window_high_dpi')),
		'webcam_control_window': bool(state_manager.get_item('webcam_control_window')),
		'webcam_mirror_window': bool(state_manager.get_item('webcam_mirror_window')),
		'webcam_mirror_window_fullscreen': bool(state_manager.get_item('webcam_mirror_window_fullscreen')),
		'webcam_mirror_window_display': int(state_manager.get_item('webcam_mirror_window_display') or 0),
		'webcam_face_preview_window': state_manager.get_item('webcam_face_preview_window') or 'control',
		'webcam_blackout_overlay': bool(state_manager.get_item('webcam_blackout_overlay')),
		'webcam_raw_window': bool(state_manager.get_item('webcam_raw_window')),
		'webcam_raw_window_fullscreen': bool(state_manager.get_item('webcam_raw_window_fullscreen')),
		'webcam_raw_window_display': int(state_manager.get_item('webcam_raw_window_display') or 0),
		'webcam_frame_generation': state_manager.get_item('webcam_frame_generation'),
		'webcam_source_faces': { face_name: source_paths for face_name, source_paths in source_face_groups.items() if face_name not in directory_source_faces },
		'webcam_source_faces_directory': source_face_directory,
		'webcam_source_face': state_manager.get_item('source_face_name')
	}
	webcam_config_content = format_webcam_config(webcam_options, settings)

	if webcam_config_content:
		return gradio.Textbox(value = webcam_config_content, visible = True)
	return gradio.Textbox(value = translator.get('uis.webcam_generate_config_failed'), visible = True)


# One entry per face, pairing the name it is selected by with the image that stands for it. The first
# image stands in for a group of several photos, since they are averaged into one identity anyway
def create_source_face_entries() -> List[Tuple[str, str]]:
	source_face_entries = []

	for face_name, source_paths in resolve_source_face_groups().items():
		source_path = get_first(source_paths)
		if source_path and is_image(source_path):
			source_face_entries.append((face_name, source_path))

	return source_face_entries


# selected_index alone is not a reliable cue once previews are off, so the selected face is marked in
# its own caption and named in the label, which no theme can style away
def create_source_face_items(source_face_name : Optional[str]) -> List[Tuple[str, str]]:
	return [ (source_path, SOURCE_FACE_SELECTED_MARKER + face_name if face_name == source_face_name else face_name) for face_name, source_path in create_source_face_entries() ]


# An unavailable window is dropped from the choices rather than offered and then refused on start.
# A config that asks for it is warned about once and falls back, so a profile written on a machine
# that has pygame still opens on one that does not
def resolve_webcam_modes(webcam_mode : Optional[str]) -> Tuple[List[WebcamMode], Optional[str]]:
	if has_window_output():
		return list(uis_choices.webcam_modes), webcam_mode
	webcam_modes = [ mode for mode in uis_choices.webcam_modes if mode != 'window' ]

	if webcam_mode == 'window':
		log_window_output_requirement()
		return webcam_modes, get_first(webcam_modes)

	return webcam_modes, webcam_mode


# Repairs the selection before anything renders it: a face that disappeared, or one named by a config
# that holds no such face, cannot stay selected or the caption would mark a face that is not shown.
# No source face is a selection rather than a face, so it is not in the gallery and must survive
# the repair instead of being treated as a face that disappeared
def resolve_source_face_selection() -> Tuple[Optional[str], List[str]]:
	source_face_names = [ face_name for face_name, _ in create_source_face_entries() ]
	source_face_name = state_manager.get_item('source_face_name')

	if source_face_name != NO_SOURCE_FACE_NAME and source_face_name not in source_face_names:
		source_face_name = get_first(source_face_names) or DEFAULT_SOURCE_FACE_NAME
		state_manager.set_item('source_face_name', source_face_name)

	return source_face_name, source_face_names


def resolve_source_face_label(source_face_name : Optional[str], source_face_names : List[str]) -> str:
	if source_face_name == NO_SOURCE_FACE_NAME or source_face_name in source_face_names:
		return translator.get('uis.webcam_source_face_gallery') + ': ' + source_face_name
	return translator.get('uis.webcam_source_face_gallery')


# Rebuilt after every upload, clear or selection, so the marker, the label and the highlight all
# describe the same face
def update_source_face_gallery() -> gradio.Gallery:
	source_face_name, source_face_names = resolve_source_face_selection()

	return gradio.Gallery(
		label = resolve_source_face_label(source_face_name, source_face_names),
		value = create_source_face_items(source_face_name),
		selected_index = source_face_names.index(source_face_name) if source_face_name in source_face_names else None
	)


# The streamer reads the selected name on its next frame and rebinds inputs prepared at startup, so
# the swap needs no inference and no restart
def select_source_face(event : gradio.SelectData) -> gradio.Gallery:
	source_face_entries = create_source_face_entries()

	if 0 <= event.index < len(source_face_entries):
		state_manager.set_item('source_face_name', source_face_entries[event.index][0])
	return update_source_face_gallery()


def update_camera_backend(camera_backend : str) -> gradio.Dropdown:
	global LOCAL_CAMERA_IDS

	local_camera_ids = detect_local_camera_ids(0, 10, camera_backend) or [ 'none' ] #type:ignore[list-item]
	LOCAL_CAMERA_IDS = list(local_camera_ids)
	return gradio.Dropdown(value = get_first(local_camera_ids), choices = local_camera_ids)
