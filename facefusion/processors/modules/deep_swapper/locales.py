from facefusion.types import Locales

LOCALES : Locales =\
{
	'en':
	{
		'help':
		{
			'model': 'choose the model responsible for swapping the face',
			'morph': 'morph between source face and target faces',
			'mask_types': 'choose the masks that shape the swapped face, learned masks come from the model and xseg masks from the face occluder model (choices: {choices})',
			'mask_erode': 'shrink (positive) or grow (negative) the deep swapper mask',
			'mask_blur': 'soften the edge of the deep swapper mask',
			'color_transfer': 'choose how the swapped face takes the color of the target face'
		},
		'uis':
		{
			'model_dropdown': 'DEEP SWAPPER MODEL',
			'morph_slider': 'DEEP SWAPPER MORPH',
			'mask_types_checkbox_group': 'DEEP SWAPPER MASK TYPES',
			'mask_erode_slider': 'DEEP SWAPPER MASK ERODE',
			'mask_blur_slider': 'DEEP SWAPPER MASK BLUR',
			'color_transfer_dropdown': 'DEEP SWAPPER COLOR TRANSFER'
		}
	}
}
