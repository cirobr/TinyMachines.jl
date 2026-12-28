module TinyMachines


export UNet, UNet5, UNet4, MobileUNet, ESPNet   # models
export unet, unet5, unet4, mobileunet, espnet   # constructors
export PReLU                                    # activation layer

import Flux
import Flux:
    Chain, SkipConnection, Parallel, Conv, ConvTranspose, DepthwiseConv,
    MaxPool, MeanPool, Upsample, 
    BatchNorm, Dropout,
    identity, relu, leakyrelu, relu6, σ, sigmoid, softmax,
    SamePad, kaiming_normal, rand32,
    @layer

include("functions/misc.jl")                # miscellaneous functions
include("functions/activationlayers.jl")    # activation layers (prelu)
include("functions/ir-blocks.jl")           # bottleneck inverted residual blocks
include("functions/esp-blocks.jl")          # efficient spatial pyramid blocks
include("functions/unet-blocks.jl")         # u-net convenience blocks
include("functions/mobileunet-blocks.jl")   # mobile-unet convenience blocks

# models
const defaultChannels = [64, 128, 256, 512, 1024]

include("models/unet5.jl")
include("models/unet4.jl")
include("models/mobileunet.jl")
include("models/espnet.jl")


end   # module
