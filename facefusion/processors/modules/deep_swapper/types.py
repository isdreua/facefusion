from typing import Any, List, Literal, TypeAlias, TypedDict

from numpy.typing import NDArray

from facefusion.types import Mask, VisionFrame

DeepSwapperInputs = TypedDict('DeepSwapperInputs',
{
	'reference_vision_frame' : VisionFrame,
	'source_vision_frames' : List[VisionFrame],
	'target_vision_frames' : List[VisionFrame],
	'temp_vision_frame' : VisionFrame,
	'temp_vision_mask' : Mask
})

DeepSwapperModel : TypeAlias = str

DeepSwapperMorph : TypeAlias = NDArray[Any]

DeepSwapperMaskType = Literal['learned-prd', 'learned-dst', 'xseg-prd', 'xseg-dst']

DeepSwapperColorTransfer = Literal['none', 'adaptive', 'rct', 'lct', 'mkl']
