"""
    struct BlockSparseMatrix{T,M,P,S,R,C} <: AbstractBlockMatrix{T}

A concrete implementation of a block sparse matrix, which is a sparse matrix composed of
smaller dense matrix blocks.

# Type Parameters

  - `T`: The element type of the matrix.
  - `M`: The type of the matrix blocks.
  - `P`: The integer type used for indexing. The integer types of `rowindices` and
    `colindices` must promote to it; the convenience constructors use their promotion.
  - `S`: The type of the scheduler.
  - `R`, `C`: The row and column index container types.

# Fields

  - `blocks`: A vector of matrix blocks that comprise the block sparse matrix.
  - `rowindices`, `colindices`: `AbstractVector`s returning the global index set for each block.
    Collections are retained without copying and may resolve shared index sets lazily.
    Their indexing must be safe for concurrent reads and remain unchanged while the matrix is used.
  - `size`: A tuple representing the size of the block sparse matrix.
  - `colors`: A vector of colors, where each color is a vector of block indices that can be
    processed in parallel without race conditions.
  - `transposecolors`: A vector of colors for the transpose matrix, where each color is a
    vector of block indices that can be processed in parallel without race conditions.
  - `scheduler`: A scheduler that manages the parallel computation of matrix-vector products.
"""
struct BlockSparseMatrix{T,M,P<:Integer,S,R,C} <: AbstractBlockMatrix{T}
    blocks::Vector{M}
    rowindices::R
    colindices::C
    size::Tuple{Int,Int}
    colors::Vector{Vector{Int}}
    transposecolors::Vector{Vector{Int}}
    scheduler::S
end

# Both public constructors validate their input through this function. The struct's
# default constructor `BlockSparseMatrix{T,M,P,S,R,C}(...)` is internal and does not.
function _validateblocksparse(
    ::Type{P}, blocks, rowindices, colindices, (rows, cols); checkbounds::Bool=true
) where {P}
    _checkindextype(P, rowindices, colindices)
    _checkcount(blocks, rowindices, colindices)
    if checkbounds
        _checkindices(rowindices, rows)
        _checkindices(colindices, cols)
    end
    return nothing
end

# Preserve the constructor with the original four explicit type parameters.
# Index containers whose integer type does not fit into `P` are converted to `P`.
function BlockSparseMatrix{T,M,P,S}(
    blocks,
    rowindices,
    colindices,
    size,
    colors,
    transposecolors,
    scheduler;
    checkbounds::Bool=true,
) where {T,M,P,S}
    rowindices = _indexsets(rowindices, P)
    colindices = _indexsets(colindices, P)
    _validateblocksparse(P, blocks, rowindices, colindices, size; checkbounds)
    return BlockSparseMatrix{T,M,P,S,typeof(rowindices),typeof(colindices)}(
        blocks, rowindices, colindices, size, colors, transposecolors, scheduler
    )
end

"""
    BlockSparseMatrix(
        blocks,
        rowindices,
        colindices,
        size::Tuple{Int,Int};
        coloringalgorithm=coloringalgorithm,
        scheduler=SerialScheduler(),
        checkbounds=true,
    )

Constructs a new `BlockSparseMatrix` instance from the given blocks, their indices, and size.

# Arguments

  - `blocks`: A vector of matrices representing the blocks.
  - `rowindices`, `colindices`: `AbstractVector`s of integer index sets. They are retained
    without copying when their element type is a concrete integer vector type (ordinary
    vectors, ranges, and views); otherwise they are converted to `Vector{Vector{P}}`.
    Every index must lie within `size`.
  - `size`: A tuple representing the size of the block sparse matrix.
  - `coloringalgorithm`: The algorithm from `GraphsColoring.jl` used to color the blocks for
    parallel computation. Defaults to `coloringalgorithm`.
  - `scheduler`: The scheduler used to manage parallel computation. Defaults to `SerialScheduler()`.
  - `checkbounds`: Check index bounds during construction (default `true`). Set to `false`
    only for indices already known to lie within `size`; all other validation remains enabled.

# Returns

  - A new `BlockSparseMatrix` instance constructed from the given blocks and size.
"""
function BlockSparseMatrix(
    blocks,
    rowindices,
    colindices,
    size::Tuple{Int,Int};
    coloringalgorithm=coloringalgorithm,
    scheduler=SerialScheduler(),
    checkbounds::Bool=true,
)
    return BlockSparseMatrix(
        blocks,
        rowindices,
        colindices,
        size[1],
        size[2];
        coloringalgorithm=coloringalgorithm,
        scheduler=scheduler,
        checkbounds=checkbounds,
    )
end

function BlockSparseMatrix(
    blocks,
    rowindices,
    colindices,
    rows::Int,
    cols::Int;
    scheduler=SerialScheduler(),
    coloringalgorithm=coloringalgorithm,
    checkbounds::Bool=true,
)
    rowindices = _indexsets(rowindices)
    colindices = _indexsets(colindices)
    P = _indextype(rowindices, colindices)
    _validateblocksparse(P, blocks, rowindices, colindices, (rows, cols); checkbounds)

    # no coloring needed for single-threaded execution
    colors, transposecolors = if isempty(blocks)
        Vector{Vector{Int}}(), Vector{Vector{Int}}()
    elseif isserial(scheduler)
        [eachindex(blocks)], [eachindex(blocks)]
    else
        colors =
            color(conflictgraph(ColorInfo(rowindices)); algorithm=coloringalgorithm).colors
        transposecolors =
            color(conflictgraph(ColorInfo(colindices)); algorithm=coloringalgorithm).colors
        colors, transposecolors
    end

    return BlockSparseMatrix{
        eltype(eltype(typeof(blocks))),
        eltype(blocks),
        P,
        typeof(scheduler),
        typeof(rowindices),
        typeof(colindices),
    }(
        blocks, rowindices, colindices, (rows, cols), colors, transposecolors, scheduler
    )
end

"""
    eachblockindex(A::BlockSparseMatrix)

Returns an iterator over the indices of the blocks in the given `BlockSparseMatrix` instance.

# Arguments

  - `A`: The `BlockSparseMatrix` instance to query.

# Returns

  - An iterator that yields the indices of the blocks in the `BlockSparseMatrix`.
"""
function eachblockindex(A::BlockSparseMatrix)
    return eachindex(A.blocks)
end

function eachblockindex(
    A::M
) where {
    Z<:BlockSparseMatrix,T,M<:Union{LinearMaps.AdjointMap{T,Z},LinearMaps.TransposeMap{T,Z}}
}
    return eachblockindex(A.lmap)
end

"""
    block(A::BlockSparseMatrix, i)

Returns the `i`-th block of the given `BlockSparseMatrix` instance.

# Arguments

  - `A`: The `BlockSparseMatrix` instance to query.
  - `i`: The index of the block to retrieve.

# Returns

  - The `i`-th block of the `BlockSparseMatrix`.
"""
function block(A::BlockSparseMatrix, i)
    return A.blocks[i]
end

function block(A::M, i) where {Z<:BlockSparseMatrix,T,M<:LinearMaps.AdjointMap{T,Z}}
    return adjoint(block(A.lmap, i))
end

function block(A::M, i) where {Z<:BlockSparseMatrix,T,M<:LinearMaps.TransposeMap{T,Z}}
    return transpose(block(A.lmap, i))
end

"""
    colors(A::BlockSparseMatrix)

Returns the colors used for multithreading in matrix-vector for the given
`BlockSparseMatrix`. These colors are created using `GraphsColoring.jl` and represent a
partitioning of the blocks into sets that can be processed in parallel without race conditions.

# Arguments

  - `A`: The `BlockSparseMatrix` instance to query.

# Returns

  - A collection of colors, where each color is a vector of block indices that can be processed in parallel.
"""
function colors(A::BlockSparseMatrix)
    return A.colors
end

"""
    transposecolors(A::BlockSparseMatrix)

Returns the colors used for multithreading in the transposed matrix-vector product computations for the
given `BlockSparseMatrix`. These colors are created using `GraphsColoring.jl` and represent a
partitioning of the blocks into sets that can be processed in parallel without race conditions.

# Arguments

  - `A`: The `BlockSparseMatrix` instance to query.

# Returns

  - A collection of colors, where each color is a vector of block indices that can be processed in parallel.
"""
function transposecolors(A::BlockSparseMatrix)
    return A.transposecolors
end

function colors(
    A::M
) where {
    Z<:BlockSparseMatrix,T,M<:Union{LinearMaps.AdjointMap{T,Z},LinearMaps.TransposeMap{T,Z}}
}
    return transposecolors(A.lmap)
end

function SparseArrays.nnz(
    A::M
) where {
    M<:Union{
        <:BlockSparseMatrix,
        LinearMaps.AdjointMap{<:Any,<:BlockSparseMatrix},
        LinearMaps.TransposeMap{<:Any,<:BlockSparseMatrix},
    },
}
    nonzeros = 0
    for blockid in eachblockindex(A)
        nonzeros += _nnz(block(A, blockid))
    end

    return nonzeros
end

function LinearMaps._unsafe_mul!(
    y::AbstractVector, A::M, x::AbstractVector, α::Number, β::Number
) where {
    Z<:BlockSparseMatrix,
    M<:Union{Z,LinearMaps.AdjointMap{<:Any,Z},LinearMaps.TransposeMap{<:Any,Z}},
}
    if iszero(β)
        fill!(y, zero(eltype(y)))
    elseif !isone(β)
        y .*= β
    end
    iszero(α) && return y
    for color in colors(A)
        @tasks for blockid in color
            @set scheduler = BlockSparseMatrices.scheduler(A)

            @inbounds LinearAlgebra.mul!(
                view(y, rowindices(A, blockid)),
                block(A, blockid),
                view(x, colindices(A, blockid)),
                α,
                true,
            )
        end
    end

    return y
end

function _appendindexdict!(dict, indices, blockid)
    for index in indices
        !haskey(dict, index) && (dict[index] = [])
        push!(dict[index], blockid)
    end
    return dict
end
