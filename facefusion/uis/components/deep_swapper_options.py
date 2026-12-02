from typing import List, Optional, Tuple

import gradio

from facefusion import state_manager, translator
from facefusion.common_helper import calculate_int_step
from facefusion.processors.core import load_processor_module
from facefusion.processors.modules.deep_swapper import choices as deep_swapper_choices
from facefusion.processors.modules.deep_swapper.types import DeepSwapperColorTransfer, DeepSwapperMaskType, DeepSwapperModel
from facefusion.uis.core import get_ui_component, register_ui_component

DEEP_SWAPPER_MODEL_DROPDOWN : Optional[gradio.Dropdown] = None
DEEP_SWAPPER_MORPH_SLIDER : Optional[gradio.Slider] = None
DEEP_SWAPPER_MASK_TYPES_CHECKBOX_GROUP : Optional[gradio.CheckboxGroup] = None
DEEP_SWAPPER_MASK_ERODE_SLIDER : Optional[gradio.Slider] = None
DEEP_SWAPPER_MASK_BLUR_SLIDER : Optional[gradio.Slider] = None
DEEP_SWAPPER_COLOR_TRANSFER_DROPDOWN : Optional[gradio.Dropdown] = None


def render() -> None:
	global DEEP_SWAPPER_MODEL_DROPDOWN
	global DEEP_SWAPPER_MORPH_SLIDER
	global DEEP_SWAPPER_MASK_TYPES_CHECKBOX_GROUP
	global DEEP_SWAPPER_MASK_ERODE_SLIDER
	global DEEP_SWAPPER_MASK_BLUR_SLIDER
	global DEEP_SWAPPER_COLOR_TRANSFER_DROPDOWN

	has_deep_swapper = 'deep_swapper' in state_manager.get_item('processors')
	DEEP_SWAPPER_MODEL_DROPDOWN = gradio.Dropdown(
		label = translator.get('uis.model_dropdown', 'facefusion.processors.modules.deep_swapper'),
		choices = deep_swapper_choices.deep_swapper_models,
		value = state_manager.get_item('deep_swapper_model'),
		visible = has_deep_swapper
	)
	DEEP_SWAPPER_MORPH_SLIDER = gradio.Slider(
		label = translator.get('uis.morph_slider', 'facefusion.processors.modules.deep_swapper'),
		value = state_manager.get_item('deep_swapper_morph'),
		step = calculate_int_step(deep_swapper_choices.deep_swapper_morph_range),
		minimum = deep_swapper_choices.deep_swapper_morph_range[0],
		maximum = deep_swapper_choices.deep_swapper_morph_range[-1],
		visible = has_deep_swapper and load_processor_module('deep_swapper').get_inference_pool() and load_processor_module('deep_swapper').has_morph_input()
	)
	DEEP_SWAPPER_MASK_TYPES_CHECKBOX_GROUP = gradio.CheckboxGroup(
		label = translator.get('uis.mask_types_checkbox_group', 'facefusion.processors.modules.deep_swapper'),
		choices = deep_swapper_choices.deep_swapper_mask_types,
		value = state_manager.get_item('deep_swapper_mask_types'),
		visible = has_deep_swapper
	)
	DEEP_SWAPPER_MASK_ERODE_SLIDER = gradio.Slider(
		label = translator.get('uis.mask_erode_slider', 'facefusion.processors.modules.deep_swapper'),
		value = state_manager.get_item('deep_swapper_mask_erode'),
		step = calculate_int_step(deep_swapper_choices.deep_swapper_mask_erode_range),
		minimum = deep_swapper_choices.deep_swapper_mask_erode_range[0],
		maximum = deep_swapper_choices.deep_swapper_mask_erode_range[-1],
		visible = has_deep_swapper
	)
	DEEP_SWAPPER_MASK_BLUR_SLIDER = gradio.Slider(
		label = translator.get('uis.mask_blur_slider', 'facefusion.processors.modules.deep_swapper'),
		value = state_manager.get_item('deep_swapper_mask_blur'),
		step = calculate_int_step(deep_swapper_choices.deep_swapper_mask_blur_range),
		minimum = deep_swapper_choices.deep_swapper_mask_blur_range[0],
		maximum = deep_swapper_choices.deep_swapper_mask_blur_range[-1],
		visible = has_deep_swapper
	)
	DEEP_SWAPPER_COLOR_TRANSFER_DROPDOWN = gradio.Dropdown(
		label = translator.get('uis.color_transfer_dropdown', 'facefusion.processors.modules.deep_swapper'),
		choices = deep_swapper_choices.deep_swapper_color_transfers,
		value = state_manager.get_item('deep_swapper_color_transfer'),
		visible = has_deep_swapper
	)
	register_ui_component('deep_swapper_model_dropdown', DEEP_SWAPPER_MODEL_DROPDOWN)
	register_ui_component('deep_swapper_morph_slider', DEEP_SWAPPER_MORPH_SLIDER)
	register_ui_component('deep_swapper_mask_types_checkbox_group', DEEP_SWAPPER_MASK_TYPES_CHECKBOX_GROUP)
	register_ui_component('deep_swapper_mask_erode_slider', DEEP_SWAPPER_MASK_ERODE_SLIDER)
	register_ui_component('deep_swapper_mask_blur_slider', DEEP_SWAPPER_MASK_BLUR_SLIDER)
	register_ui_component('deep_swapper_color_transfer_dropdown', DEEP_SWAPPER_COLOR_TRANSFER_DROPDOWN)


def listen() -> None:
	DEEP_SWAPPER_MODEL_DROPDOWN.change(update_deep_swapper_model, inputs = DEEP_SWAPPER_MODEL_DROPDOWN, outputs = [ DEEP_SWAPPER_MODEL_DROPDOWN, DEEP_SWAPPER_MORPH_SLIDER ])
	DEEP_SWAPPER_MORPH_SLIDER.release(update_deep_swapper_morph, inputs = DEEP_SWAPPER_MORPH_SLIDER)
	DEEP_SWAPPER_MASK_TYPES_CHECKBOX_GROUP.change(update_deep_swapper_mask_types, inputs = DEEP_SWAPPER_MASK_TYPES_CHECKBOX_GROUP, outputs = DEEP_SWAPPER_MASK_TYPES_CHECKBOX_GROUP)
	DEEP_SWAPPER_MASK_ERODE_SLIDER.release(update_deep_swapper_mask_erode, inputs = DEEP_SWAPPER_MASK_ERODE_SLIDER)
	DEEP_SWAPPER_MASK_BLUR_SLIDER.release(update_deep_swapper_mask_blur, inputs = DEEP_SWAPPER_MASK_BLUR_SLIDER)
	DEEP_SWAPPER_COLOR_TRANSFER_DROPDOWN.change(update_deep_swapper_color_transfer, inputs = DEEP_SWAPPER_COLOR_TRANSFER_DROPDOWN)

	processors_checkbox_group = get_ui_component('processors_checkbox_group')
	if processors_checkbox_group:
		processors_checkbox_group.change(remote_update, inputs = processors_checkbox_group, outputs = [ DEEP_SWAPPER_MODEL_DROPDOWN, DEEP_SWAPPER_MORPH_SLIDER, DEEP_SWAPPER_MASK_TYPES_CHECKBOX_GROUP, DEEP_SWAPPER_MASK_ERODE_SLIDER, DEEP_SWAPPER_MASK_BLUR_SLIDER, DEEP_SWAPPER_COLOR_TRANSFER_DROPDOWN ])


def remote_update(processors : List[str]) -> Tuple[gradio.Dropdown, gradio.Slider, gradio.CheckboxGroup, gradio.Slider, gradio.Slider, gradio.Dropdown]:
	has_deep_swapper = 'deep_swapper' in processors
	return gradio.Dropdown(visible = has_deep_swapper), gradio.Slider(visible = has_deep_swapper and load_processor_module('deep_swapper').get_inference_pool() and load_processor_module('deep_swapper').has_morph_input()), gradio.CheckboxGroup(visible = has_deep_swapper), gradio.Slider(visible = has_deep_swapper), gradio.Slider(visible = has_deep_swapper), gradio.Dropdown(visible = has_deep_swapper)


def update_deep_swapper_model(deep_swapper_model : DeepSwapperModel) -> Tuple[gradio.Dropdown, gradio.Slider]:
	deep_swapper_module = load_processor_module('deep_swapper')
	deep_swapper_module.clear_inference_pool()
	state_manager.set_item('deep_swapper_model', deep_swapper_model)

	if deep_swapper_module.pre_check():
		return gradio.Dropdown(value = state_manager.get_item('deep_swapper_model')), gradio.Slider(visible = deep_swapper_module.has_morph_input())
	return gradio.Dropdown(), gradio.Slider()


def update_deep_swapper_morph(deep_swapper_morph : int) -> None:
	state_manager.set_item('deep_swapper_morph', deep_swapper_morph)


# Unticking the last box would leave nothing to shape the swap, so the selection falls back to the
# default pair, the same fallback the processor applies
def update_deep_swapper_mask_types(deep_swapper_mask_types : List[DeepSwapperMaskType]) -> gradio.CheckboxGroup:
	deep_swapper_mask_types = deep_swapper_mask_types or [ 'learned-prd', 'learned-dst' ]
	state_manager.set_item('deep_swapper_mask_types', deep_swapper_mask_types)
	return gradio.CheckboxGroup(value = state_manager.get_item('deep_swapper_mask_types'))


def update_deep_swapper_mask_erode(deep_swapper_mask_erode : int) -> None:
	state_manager.set_item('deep_swapper_mask_erode', int(deep_swapper_mask_erode))


def update_deep_swapper_mask_blur(deep_swapper_mask_blur : int) -> None:
	state_manager.set_item('deep_swapper_mask_blur', int(deep_swapper_mask_blur))


def update_deep_swapper_color_transfer(deep_swapper_color_transfer : DeepSwapperColorTransfer) -> None:
	state_manager.set_item('deep_swapper_color_transfer', deep_swapper_color_transfer)
