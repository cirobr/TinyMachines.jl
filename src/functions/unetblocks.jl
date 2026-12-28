# convolution + batch normalization
CB(ch_in::Int, ch_out::Int, activation::Function=identity) = 
    Chain(
        Conv((3,3), ch_in=>ch_out; stride=1, pad=1, init=kaiming_normal(), bias=false),
        BatchNorm(ch_out, activation), # bias=false in prior conv
        Conv((3,3), ch_out=>ch_out; stride=1, pad=1, init=kaiming_normal(), bias=false),
        BatchNorm(ch_out, activation), # bias=false in prior conv
    )


# maxpooling + convolution + batch normalization
MCB(ch_in::Int, ch_out::Int, activation::Function=identity) = 
    Chain(
        MaxPool((2,2); stride=2),
        Conv((3,3), ch_in=>ch_out; stride=1, pad=1, init=kaiming_normal(), bias=false),
        BatchNorm(ch_out, activation), # bias=false in prior conv
        Conv((3,3), ch_out=>ch_out; stride=1, pad=1, init=kaiming_normal(), bias=false),
        BatchNorm(ch_out, activation), # bias=false in prior conv
    )


# up sampling
UCB(ch_in::Int, ch_out::Int, activation::Function=identity) = 
    Chain(
        Upsample(:bilinear, scale = 2),
        Conv((3,3), ch_in=>ch_out; stride=1, pad=1, init=kaiming_normal(), bias=false),
        BatchNorm(ch_out, activation), # bias=false in prior conv
        Conv((3,3), ch_out=>ch_out; stride=1, pad=1, init=kaiming_normal(), bias=false),
        BatchNorm(ch_out, activation), # bias=false in prior conv
    )
