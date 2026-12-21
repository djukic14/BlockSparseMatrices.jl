using Test
using BlockSparseMatrices
using SparseArrays
using JLD2
using LinearAlgebra
using LinearMaps
using OhMyThreads
using UnicodePlots

@testset "VariableBlockCompressedRowStorage" begin
    blockdict = load(
        joinpath(pkgdir(BlockSparseMatrices), "test", "assets", "vbcrsexample.jld2")
    )["blockdict"]

    for example in ["sphere", "cuboid"]
        (blocks, testindices, trialindices) = blockdict[example]

        sze = (maximum(maximum, testindices), maximum(maximum, trialindices))

        b = BlockSparseMatrix(blocks, testindices, trialindices, sze;)

        for v in [
            VariableBlockCompressedRowStorage(
                blocks,
                first.(testindices),
                first.(trialindices),
                sze;
                scheduler=SerialScheduler(),
            ),
            VariableBlockCompressedRowStorage(b; scheduler=DynamicScheduler()),
        ]
            @test nnz(b) == nnz(v)

            for _ in 1:10
                x = randn(sze[2])
                @test maximum(abs, b * x - v * x) / maximum(abs, b * x) < 1e-13
                @test er = maximum(abs, b' * x - v' * x) / maximum(abs, b * x) < 1e-13
                @test er =
                    maximum(abs, transpose(b) * x - transpose(v) * x) /
                    maximum(abs, b * x) < 1e-13

                s = sparse(v)
                x = randn(sze[2])
                @test er = maximum(abs, s * x - v * x) / maximum(abs, s * x) < 1e-13
                @test er = maximum(abs, s' * x - v' * x) / maximum(abs, s * x) < 1e-13
                @test er =
                    maximum(abs, transpose(s) * x - transpose(v) * x) /
                    maximum(abs, s * x) < 1e-13
            end
        end
    end
end

@testset "SymmetricBlockMatrix to VariableBlockCompressedRowStorage" begin
    blockdict = load(
        joinpath(
            pkgdir(BlockSparseMatrices), "test", "assets", "symmetricvbcrsexample.jld2"
        ),
    )["blockdict"]

    for example in ["sphere", "cuboid"]
        (diagonalblocks, diagonalindices, offblocks, testindices, trialindices) = blockdict[example]

        sze = (maximum(maximum, diagonalindices), maximum(maximum, diagonalindices))

        s = SymmetricBlockMatrix(
            diagonalblocks, diagonalindices, offblocks, testindices, trialindices, sze
        )

        v = VariableBlockCompressedRowStorage(s)

        @test nnz(s) == nnz(v)

        for _ in 1:10
            x = randn(sze[2])
            @test maximum(abs, s * x - v * x) / maximum(abs, s * x) < 1e-13
            @test er = maximum(abs, s' * x - v' * x) / maximum(abs, s * x) < 1e-13
            @test er =
                maximum(abs, transpose(s) * x - transpose(v) * x) / maximum(abs, s * x) <
                1e-13

            s = sparse(v)
            x = randn(sze[2])
            @test er = maximum(abs, s * x - v * x) / maximum(abs, s * x) < 1e-13
            @test er = maximum(abs, s' * x - v' * x) / maximum(abs, s * x) < 1e-13
            @test er =
                maximum(abs, transpose(s) * x - transpose(v) * x) / maximum(abs, s * x) <
                1e-13
        end
    end
end

@testset "VariableBlockCompressedRowStorage scaling and empty input" begin
    A = BlockSparseMatrix([[1.0 2.0; 3.0 4.0]], [1:2], [3:4], (4, 4))
    V = VariableBlockCompressedRowStorage(A)
    R = Matrix(sparse(A))
    x = collect(1.0:4.0)
    for op in (identity, transpose, adjoint)
        B, RB = op(V), op(R)
        # β = 0 discards NaN in y; α = 0 also ignores NaN in x.
        @test mul!(fill(NaN, 4), B, x, 1.0, 0.0) == RB * x
        @test mul!(fill(NaN, 4), B, x, 2, 0) == 2 * RB * x
        @test mul!(fill(NaN, 4), B, fill(NaN, 4), 0.0, 0.0) == zeros(4)
        @test mul!(ones(4), B, fill(NaN, 4), 0, 2.0) == fill(2.0, 4)
        @test mul!(ones(4), B, x, 1.0, 3.0) == RB * x .+ 3
    end

    E = VariableBlockCompressedRowStorage(Matrix{Float64}[], Int[], Int[], (3, 3))
    @test size(E) == (3, 3)
    @test typeof(E) ==
        typeof(VariableBlockCompressedRowStorage([ones(1, 1)], [1], [1], (3, 3)))
    @test E * ones(3) == zeros(3)
    @test transpose(E) * ones(3) == zeros(3)
    @test_throws ArgumentError VariableBlockCompressedRowStorage([], [], [], (3, 3))
end

@testset "VariableBlockCompressedRowStorage conversion block type" begin
    # Abstractly typed blocks take the element type from the blocks.
    A = BlockSparseMatrix(AbstractMatrix[ones(2, 2)], [1:2], [3:4], (4, 4))
    @test eltype(A) == Float64
    @test A * ones(4) == [2.0, 2.0, 0.0, 0.0]
    V = VariableBlockCompressedRowStorage(A)
    @test V isa VariableBlockCompressedRowStorage{Float64,AbstractMatrix}
    @test V * ones(4) == A * ones(4)

    # Real diagonal and complex off-diagonal blocks share one block type.
    S = SymmetricBlockMatrix([ones(2, 2)], [1:2], [fill(1.0im, 2, 2)], [1:2], [3:4], (4, 4))
    W = VariableBlockCompressedRowStorage(S)
    @test W isa VariableBlockCompressedRowStorage{ComplexF64,Matrix{ComplexF64}}
    @test W * ones(4) ≈ S * ones(4)
    @test transpose(W) * ones(4) ≈ transpose(S) * ones(4)

    # An empty conversion keeps the requested element type.
    E = SymmetricBlockMatrix{ComplexF64}(
        Matrix{Float64}[],
        Vector{Int}[],
        Matrix{Float64}[],
        Vector{Int}[],
        Vector{Int}[],
        (2, 2),
    )
    @test eltype(VariableBlockCompressedRowStorage(E)) == ComplexF64

    # Matching concrete block types are kept.
    S2 = SymmetricBlockMatrix([ones(2, 2)], [1:2], [ones(2, 2)], [1:2], [3:4], (4, 4))
    @test VariableBlockCompressedRowStorage(S2) isa
        VariableBlockCompressedRowStorage{Float64,Matrix{Float64}}

    # Blocks of an abstract type with the matrix's element type are not densified.
    F = [1.0 2.0; 3.0 4.0]
    x = collect(1.0:4.0)
    G = BlockSparseMatrix(
        AbstractMatrix{Float64}[sparse(F), F], [1:2, 3:4], [1:2, 3:4], (4, 4)
    )
    VG = VariableBlockCompressedRowStorage(G)
    @test typeof.(VG.blocks) == [typeof(sparse(F)), Matrix{Float64}]

    # An empty collection does not affect the block type.
    H = SymmetricBlockMatrix(
        Matrix{Float64}[], UnitRange{Int}[], [sparse(F)], [1:2], [3:4], (4, 4)
    )
    VH = VariableBlockCompressedRowStorage(H)
    @test eltype(VH.blocks) == typeof(sparse(F))

    D = SymmetricBlockMatrix(
        [F + F'], [1:2], Matrix{ComplexF64}[], UnitRange{Int}[], UnitRange{Int}[], (4, 4)
    )
    VD = VariableBlockCompressedRowStorage(D)
    @test VD isa VariableBlockCompressedRowStorage{Float64,Matrix{Float64}}
    @test VD * x ≈ D * x

    # Sparse off-diagonal blocks stay sparse next to dense diagonal blocks.
    J = SymmetricBlockMatrix([F + F'], [1:2], [sparse(F)], [1:2], [3:4], (4, 4))
    VJ = VariableBlockCompressedRowStorage(J)
    @test count(b -> b isa Matrix, VJ.blocks) == 1

    # Neither are sparse blocks whose element type is not declared or differs from T.
    K = BlockSparseMatrix(AbstractMatrix[sparse(F)], [1:2], [1:2], (4, 4))
    VK = VariableBlockCompressedRowStorage(K)
    @test VK.blocks[1] isa SparseMatrixCSC
    L = SymmetricBlockMatrix([F + F'], [1:2], [sparse(F * 1im)], [1:2], [3:4], (4, 4))
    VL = VariableBlockCompressedRowStorage(L)
    @test eltype(VL) == ComplexF64
    @test count(b -> b isa Matrix, VL.blocks) == 1

    # Views, whose transposes are not views.
    vw = [view(F, 1:2, 1:2)]
    N = SymmetricBlockMatrix(vw, [1:2], vw, [1:2], [3:4], (4, 4))
    VN = VariableBlockCompressedRowStorage(N)

    # Linear maps, whose type does not declare the element type.
    O = BlockSparseMatrix([LinearMap(F)], [1:2], [3:4], (4, 4))
    VO = VariableBlockCompressedRowStorage(O)
    Q = SymmetricBlockMatrix{Float64}([F], [1:2], [LinearMap(F)], [1:2], [3:4], (4, 4))
    VQ = VariableBlockCompressedRowStorage(Q)
    VP = VariableBlockCompressedRowStorage([LinearMap(F)], [1], [3], (4, 4))
    for V in (VO, VQ, VP)
        @test eltype(V) == Float64
        @test any(b -> b isa LinearMap, V.blocks)
        @test V * x isa Vector{Float64}
    end
    for op in (identity, transpose, adjoint)
        @test op(VO) * x ≈ op([zeros(2, 2) F; zeros(2, 4)]) * x
        @test op(VP) * x ≈ op(VO) * x
        @test op(VQ) * x ≈ op([F F; transpose(F) zeros(2, 2)]) * x
    end

    for (A, V) in ((G, VG), (H, VH), (J, VJ), (K, VK), (L, VL), (N, VN)),
        op in (identity, transpose, adjoint)

        @test op(V) * x ≈ op(Matrix(sparse(A))) * x
    end
end

@testset "VariableBlockCompressedRowStorage input lengths" begin
    for (blocks, rows, cols) in (
        (Matrix{Float64}[], [1, 2], [7]),
        ([ones(1, 1)], Int[], Int[]),
        ([ones(1, 1)], [1], [1, 2]),
    )
        @test_throws ArgumentError VariableBlockCompressedRowStorage(
            blocks, rows, cols, (4, 4)
        )
    end
    E = VariableBlockCompressedRowStorage(Matrix{Float64}[], Integer[], Integer[], (3, 3))
    @test E isa VariableBlockCompressedRowStorage{Float64,Matrix{Float64},Int}

    # Empty inputs that are not vectors.
    @test_throws ArgumentError VariableBlockCompressedRowStorage((), (), (), (3, 3))
    @test VariableBlockCompressedRowStorage(Matrix{Float64}[], (), (), (3, 3)) isa
        VariableBlockCompressedRowStorage{Float64,Matrix{Float64},Int}
end

@testset "VariableBlockCompressedRowStorage types from all entries" begin
    # Mixed block types: the block type is the declared one, as for a BlockSparseMatrix.
    S = sparse([1.0 2.0; 0.0 3.0])
    blocks = AbstractMatrix[ones(2, 2), S]
    V = VariableBlockCompressedRowStorage(blocks, [1, 3], [3, 1], (4, 4))
    A = BlockSparseMatrix(blocks, [1:2, 3:4], [3:4, 1:2], (4, 4))
    @test V isa VariableBlockCompressedRowStorage{Float64,AbstractMatrix,Int}
    @test eltype(V) == eltype(A)
    x = rand(4)
    for op in (identity, transpose, adjoint)
        @test op(V) * x ≈ op(A) * x
    end

    # Mixed element types: promoted over all blocks, not taken from the first one.
    C = AbstractMatrix[ones(2, 2), [im 0; 0 1.0]]
    VC = VariableBlockCompressedRowStorage(C, [1, 3], [3, 1], (4, 4))
    AC = BlockSparseMatrix(C, [1:2, 3:4], [3:4, 1:2], (4, 4))
    @test eltype(VC) == eltype(AC) == ComplexF64
    @test VC * x ≈ AC * x

    # Mixed index types: promoted over all row and column indices.
    VI = VariableBlockCompressedRowStorage(
        [ones(2, 2), ones(2, 2)], Integer[Int32(1), 3], Int16[3, 1], (4, 4)
    )
    @test VI isa VariableBlockCompressedRowStorage{Float64,Matrix{Float64},Int}
    VJ = VariableBlockCompressedRowStorage([ones(2, 2)], Int32[1], Int16[3], (4, 4))
    @test VJ isa VariableBlockCompressedRowStorage{Float64,Matrix{Float64},Int32}
    @test_throws ArgumentError VariableBlockCompressedRowStorage(
        [ones(2, 2)], Any[1.0], [3], (4, 4)
    )
end
