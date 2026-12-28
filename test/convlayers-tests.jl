@info "conv layers tests..."

# @test size(tm.Conv1(3, 1)(x3)) == (256,256,1,1)

# @test size(tm.Conv2(3, 1)(x3)) == (128,128,1,1)

# @test size(tm.Conv3(3, 1)(x3)) == (256,256,1,1)
# @test size(tm.Conv3(3, 1; stride=2)(x3)) == (128,128,1,1)

@test size(tm.ConvTr2(3, 1)(x3)) == (512,512,1,1)
# @test size(tm.ConvTrK4(3, 1)(x3)) == (512,512,1,1)

# @test size(tm.DilatedConv3(3,1; stride=1, dilation=1)(x3)) == (256,256,1,1)
# @test size(tm.DilatedConv3(3,1; stride=1, dilation=2)(x3)) == (256,256,1,1)
# @test size(tm.DilatedConv3(3,1; stride=2, dilation=1)(x3)) == (128,128,1,1)
# @test size(tm.DilatedConv3(3,1; stride=2, dilation=2)(x3)) == (128,128,1,1)
