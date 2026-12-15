"""
    struct SymmetricBlockMatrix{T,D,P,M,S,DI,R,C} <: AbstractBlockMatrix{T}

A concrete implementation of a symmetric block matrix, which is a block matrix where the
off-diagonal blocks are shared between the upper and lower triangular parts.
The diagonal blocks are symmetric as well.

# Type Parameters

  - `T`: The element type of the matrix.
  - `D`: The type of the diagonal matrix blocks.
  - `P`: The integer type used for indexing. The integer types of all index containers
    must promote to it; the convenience constructors use their promotion.
  - `M`: The type of the off-diagonal matrix blocks.
  - `S`: The type of the scheduler.
  - `DI`, `R`, `C`: The diagonal, row, and column index container types.

# Fields

  - `diagonals`: A vector of diagonal matrix blocks.
  - `diagonalindices`: An `AbstractVector` of index sets for the diagonal blocks.
  - `offdiagonals`: A vector of off-diagonal matrix blocks.
  - `rowindices`, `colindices`: `AbstractVector`s of index sets for the off-diagonal blocks.
    Index containers are retained without copying and may resolve shared index sets lazily.
    Their indexing must be safe for concurrent reads and remain unchanged while the matrix is used.
  - `size`: A tuple representing the size of the symmetric block matrix.
  - `diagonalcolors`: A vector of colors for the diagonal blocks, where each color is a vector
    of block indices that can be processed in parallel without race conditions.
  - `offdiagonalcolors`: A vector of colors for the off-diagonal blocks, where each color is a
    vector of block indices that can be processed in parallel without race conditions.
  - `transposeoffdiagonalcolors`: A vector of colors for the transposed off-diagonal blocks,
    where each color is a vector of block indices that can be processed in parallel without
    race conditions.
  - `scheduler`: A scheduler that manages the parallel computation of matrix-vector products.
"""
struct SymmetricBlockMatrix{T,D,P,M,S,DI,R,C} <: AbstractBlockMatrix{T}
    diagonals::Vector{D}
    diagonalindices::DI
    offdiagonals::Vector{M}
    rowindices::R
    colindices::C
    size::Tuple{Int,Int}
    diagonalcolors::Vector{Vector{Int}}
    offdiagonalcolors::Vector{Vector{Int}}
    transposeoffdiagonalcolors::Vector{Vector{Int}}
    scheduler::S
end

# Both public constructors validate their input through this function. The struct's
# default constructor `SymmetricBlockMatrix{T,D,P,M,S,DI,R,C}(...)` is internal and does
# not. Each index set is used for both rows and columns (off-diagonal blocks also act
# transposed), so the matrix must be square and every index must lie within its size.
function _validatesymmetric(
    ::Type{P},
    diagonals,
    diagonalindices,
    offdiagonals,
    rowindices,
    colindices,
    (rows, cols);
    checkbounds::Bool=true,
) where {P}
    rows == cols || throw(
        ArgumentError("A SymmetricBlockMatrix must be square, got size ($rows, $cols)")
    )
    _checkindextype(P, diagonalindices, rowindices, colindices)
    _checkcount(diagonals, diagonalindices)
    _checkcount(offdiagonals, rowindices, colindices)
    if checkbounds
        for indices in (diagonalindices, rowindices, colindices)
            _checkindices(indices, rows)
        end
    end
    return nothing
end

# Preserve the constructor with the original five explicit type parameters.
# Index containers whose integer type does not fit into `P` are converted to `P`.
function SymmetricBlockMatrix{T,D,P,M,S}(
    diagonals,
    diagonalindices,
    offdiagonals,
    rowindices,
    colindices,
    size,
    diagonalcolors,
    offdiagonalcolors,
    transposeoffdiagonalcolors,
    scheduler;
    checkbounds::Bool=true,
) where {T,D,P,M,S}
    diagonalindices = _indexsets(diagonalindices, P)
    rowindices = _indexsets(rowindices, P)
    colindices = _indexsets(colindices, P)
    _validatesymmetric(
        P,
        diagonals,
        diagonalindices,
        offdiagonals,
        rowindices,
        colindices,
        size;
        checkbounds,
    )
    return SymmetricBlockMatrix{
        T,D,P,M,S,typeof(diagonalindices),typeof(rowindices),typeof(colindices)
    }(
        diagonals,
        diagonalindices,
        offdiagonals,
        rowindices,
        colindices,
        size,
        diagonalcolors,
        offdiagonalcolors,
        transposeoffdiagonalcolors,
        scheduler,
    )
end

"""
    SymmetricBlockMatrix(
        diagonals,
        diagonalindices,
        offdiagonals,
        rowindices,
        colindices,
        size::Tuple{Int,Int};
        coloringalgorithm=coloringalgorithm,
        scheduler=SerialScheduler(),
        checkbounds=true,
    )

Constructs a new `SymmetricBlockMatrix` instance from the given diagonal and off-diagonal blocks with their indices.

Either block collection may be empty. For a fully empty matrix with untyped block
collections, use `SymmetricBlockMatrix{T}(..., size)` to supply the element type.
`SerialScheduler()` skips conflict graphs and coloring.

# Arguments

  - `diagonals`: A vector of diagonal matrix blocks.
  - `diagonalindices`: An `AbstractVector` of index sets for the diagonal blocks.
  - `offdiagonals`: A vector of off-diagonal matrix blocks.
  - `rowindices`, `colindices`: `AbstractVector`s of integer index sets. They are retained
    without copying when their element type is a concrete integer vector type (ordinary
    vectors, ranges, and views); otherwise they are converted to `Vector{Vector{P}}`.
    The matrix must be square and every index must lie within its size.
  - `size`: A tuple representing the size of the symmetric block matrix.
  - `coloringalgorithm`: The algorithm from `GraphsColoring.jl` used to color blocks for
    parallel computation. Defaults to `WorkstreamDSATUR`.
  - `scheduler`: The scheduler used to manage parallel computation. Defaults to `SerialScheduler()`.
  - `checkbounds`: Check index bounds during construction (default `true`). Set to `false`
    only for indices already known to lie within `size`; all other validation remains enabled.

# Returns

  - A new `SymmetricBlockMatrix` instance constructed from the given blocks and indices.
"""
function SymmetricBlockMatrix(
    diagonals,
    diagonalindices,
    offdiagonals,
    rowindices,
    colindices,
    size::Tuple{Int,Int};
    coloringalgorithm=coloringalgorithm,
    scheduler=SerialScheduler(),
    checkbounds::Bool=true,
)
    return SymmetricBlockMatrix(
        diagonals,
        diagonalindices,
        offdiagonals,
        rowindices,
        colindices,
        size[1],
        size[2];
        coloringalgorithm=coloringalgorithm,
        scheduler=scheduler,
        checkbounds=checkbounds,
    )
end

function SymmetricBlockMatrix(
    diagonals::Vector{D},
    diagonalindices,
    offdiagonals::Vector{M},
    rowindices,
    colindices,
    rows::Int,
    cols::Int;
    scheduler=SerialScheduler(),
    coloringalgorithm=coloringalgorithm,
    checkbounds::Bool=true,
) where {D,M}
    T = _symmetriceltype(diagonals, offdiagonals)
    return SymmetricBlockMatrix{T}(
        diagonals,
        diagonalindices,
        offdiagonals,
        rowindices,
        colindices,
        rows,
        cols;
        scheduler=scheduler,
        coloringalgorithm=coloringalgorithm,
        checkbounds=checkbounds,
    )
end

# The promotion of the element types of all non-empty block collections, so neither
# diagonal nor off-diagonal entries are truncated. Without blocks, use the declared block
# types. Plain branches keep this inferable if the declared element types are concrete.
function _symmetriceltype(diagonals::Vector{D}, offdiagonals::Vector{M}) where {D,M}
    if isempty(diagonals) && isempty(offdiagonals)
        T = promote_type(_declaredeltype(D), _declaredeltype(M))
        T === Union{} && throw(
            ArgumentError(
                "Specify the element type as SymmetricBlockMatrix{T} for an empty matrix with untyped blocks",
            ),
        )
        return T
    end
    isempty(diagonals) && return _blockeltype(offdiagonals)
    isempty(offdiagonals) && return _blockeltype(diagonals)
    return promote_type(_blockeltype(diagonals), _blockeltype(offdiagonals))
end

# The element type of block type `B`, or `Union{}` if `B` does not specify one.
function _declaredeltype(B)
    return B <: AbstractMatrix && isconcretetype(eltype(B)) ? eltype(B) : Union{}
end

function _symmetricblockcolors(blocks, indices, scheduler, coloringalgorithm)
    if isempty(blocks)
        return Vector{Vector{Int}}()
    elseif isserial(scheduler)
        return [collect(eachindex(blocks))]
    else
        return color(conflictgraph(ColorInfo(indices)); algorithm=coloringalgorithm).colors
    end
end

function SymmetricBlockMatrix{T}(
    diagonals,
    diagonalindices,
    offdiagonals,
    rowindices,
    colindices,
    size::Tuple{Int,Int};
    scheduler=SerialScheduler(),
    coloringalgorithm=coloringalgorithm,
    checkbounds::Bool=true,
) where {T}
    return SymmetricBlockMatrix{T}(
        diagonals,
        diagonalindices,
        offdiagonals,
        rowindices,
        colindices,
        size[1],
        size[2];
        scheduler=scheduler,
        coloringalgorithm=coloringalgorithm,
        checkbounds=checkbounds,
    )
end

function SymmetricBlockMatrix{T}(
    diagonals::Vector{D},
    diagonalindices,
    offdiagonals::Vector{M},
    rowindices,
    colindices,
    rows::Int,
    cols::Int;
    scheduler=SerialScheduler(),
    coloringalgorithm=coloringalgorithm,
    checkbounds::Bool=true,
) where {T,D,M}
    diagonalindices = _indexsets(diagonalindices)
    rowindices = _indexsets(rowindices)
    colindices = _indexsets(colindices)
    P = _indextype(diagonalindices, rowindices, colindices)
    _validatesymmetric(
        P,
        diagonals,
        diagonalindices,
        offdiagonals,
        rowindices,
        colindices,
        (rows, cols);
        checkbounds,
    )

    # no coloring needed for single-threaded execution
    diagonalcolors = _symmetricblockcolors(
        diagonals, diagonalindices, scheduler, coloringalgorithm
    )
    offdiagonalcolors = _symmetricblockcolors(
        offdiagonals, rowindices, scheduler, coloringalgorithm
    )
    transposeoffdiagonalcolors = _symmetricblockcolors(
        offdiagonals, colindices, scheduler, coloringalgorithm
    )
    return SymmetricBlockMatrix{
        T,
        D,
        P,
        M,
        typeof(scheduler),
        typeof(diagonalindices),
        typeof(rowindices),
        typeof(colindices),
    }(
        diagonals,
        diagonalindices,
        offdiagonals,
        rowindices,
        colindices,
        (rows, cols),
        diagonalcolors,
        offdiagonalcolors,
        transposeoffdiagonalcolors,
        scheduler,
    )
end

"""
    eachoffdiagonalindex(A::SymmetricBlockMatrix)

Returns an iterator over the indices of the off-diagonal blocks in the given
`SymmetricBlockMatrix` instance.

# Arguments

  - `A`: The `SymmetricBlockMatrix` instance to query.

# Returns

  - An iterator that yields the indices of the off-diagonal blocks in the `SymmetricBlockMatrix`.
"""
function eachoffdiagonalindex(A::SymmetricBlockMatrix)
    return eachindex(A.offdiagonals)
end

"""
    eachdiagonalindex(A::SymmetricBlockMatrix)

Returns an iterator over the indices of the diagonal blocks in the given `SymmetricBlockMatrix` instance.

# Arguments

  - `A`: The `SymmetricBlockMatrix` instance to query.

# Returns

  - An iterator that yields the indices of the diagonal blocks in the `SymmetricBlockMatrix`.
"""
function eachdiagonalindex(A::SymmetricBlockMatrix)
    return eachindex(A.diagonals)
end

function eachoffdiagonalindex(
    A::M
) where {
    Z<:SymmetricBlockMatrix,
    T,
    M<:Union{LinearMaps.AdjointMap{T,Z},LinearMaps.TransposeMap{T,Z}},
}
    return eachoffdiagonalindex(A.lmap)
end

function eachdiagonalindex(
    A::M
) where {
    Z<:SymmetricBlockMatrix,
    T,
    M<:Union{LinearMaps.AdjointMap{T,Z},LinearMaps.TransposeMap{T,Z}},
}
    return eachdiagonalindex(A.lmap)
end

"""
    offdiagonal(A::SymmetricBlockMatrix, i)

Returns the `i`-th off-diagonal block of the given `SymmetricBlockMatrix` instance.

# Arguments

  - `A`: The `SymmetricBlockMatrix` instance to query.
  - `i`: The index of the off-diagonal block to retrieve.

# Returns

  - The `i`-th off-diagonal block of the `SymmetricBlockMatrix`.
"""
function offdiagonal(A::SymmetricBlockMatrix, i)
    return A.offdiagonals[i]
end

"""
    diagonal(A::SymmetricBlockMatrix, i)

Returns the `i`-th diagonal block of the given `SymmetricBlockMatrix` instance.

# Arguments

  - `A`: The `SymmetricBlockMatrix` instance to query.
  - `i`: The index of the diagonal block to retrieve.

# Returns

  - The `i`-th diagonal block of the `SymmetricBlockMatrix`.
"""
function diagonal(A::SymmetricBlockMatrix, i)
    return A.diagonals[i]
end

function offdiagonal(
    A::M, i
) where {Z<:SymmetricBlockMatrix,T,M<:LinearMaps.AdjointMap{T,Z}}
    return adjoint(offdiagonal(A.lmap, i))
end

function diagonal(A::M, i) where {Z<:SymmetricBlockMatrix,T,M<:LinearMaps.AdjointMap{T,Z}}
    return adjoint(diagonal(A.lmap, i))
end

function offdiagonal(
    A::M, i
) where {Z<:SymmetricBlockMatrix,T,M<:LinearMaps.TransposeMap{T,Z}}
    return transpose(offdiagonal(A.lmap, i))
end

function diagonal(A::M, i) where {Z<:SymmetricBlockMatrix,T,M<:LinearMaps.TransposeMap{T,Z}}
    return transpose(diagonal(A.lmap, i))
end

"""
    diagonalcolors(A::SymmetricBlockMatrix)

Returns the colors used for the diagonal blocks of the given `SymmetricBlockMatrix` instance.
These colors are used to coordinate parallel computation and avoid race conditions.

# Arguments

  - `A`: The `SymmetricBlockMatrix` instance to query.

# Returns

  - A vector of colors, where each color is a vector of diagonal block indices that can be
    processed in parallel without race conditions.
"""
function diagonalcolors(A::SymmetricBlockMatrix)
    return A.diagonalcolors
end

function diagonalcolors(
    A::M
) where {
    Z<:SymmetricBlockMatrix,
    T,
    M<:Union{LinearMaps.AdjointMap{T,Z},LinearMaps.TransposeMap{T,Z}},
}
    return diagonalcolors(A.lmap)
end

"""
    offdiagonalcolors(A::SymmetricBlockMatrix)

Returns the colors used for the off-diagonal blocks of the given `SymmetricBlockMatrix`
instance. These colors are used to coordinate parallel computation and avoid race conditions.

# Arguments

  - `A`: The `SymmetricBlockMatrix` instance to query.

# Returns

  - A vector of colors, where each color is a vector of off-diagonal block indices that can be
    processed in parallel without race conditions.
"""
function offdiagonalcolors(A::SymmetricBlockMatrix)
    return A.offdiagonalcolors
end

"""
    transposeoffdiagonalcolors(A::SymmetricBlockMatrix)

Returns the colors used for the transposed off-diagonal blocks of the given
`SymmetricBlockMatrix` instance. These colors are used to coordinate parallel computation
and avoid race conditions when computing the transpose of the matrix.

# Arguments

  - `A`: The `SymmetricBlockMatrix` instance to query.

# Returns

  - A vector of colors, where each color is a vector of transposed off-diagonal block indices
    that can be processed in parallel without race conditions.
"""
function transposeoffdiagonalcolors(A::SymmetricBlockMatrix)
    return A.transposeoffdiagonalcolors
end

function transposeoffdiagonalcolors(
    A::M
) where {
    Z<:SymmetricBlockMatrix,
    T,
    M<:Union{LinearMaps.AdjointMap{T,Z},LinearMaps.TransposeMap{T,Z}},
}
    return offdiagonalcolors(A.lmap)
end

function offdiagonalcolors(
    A::M
) where {
    Z<:SymmetricBlockMatrix,
    T,
    M<:Union{LinearMaps.AdjointMap{T,Z},LinearMaps.TransposeMap{T,Z}},
}
    return transposeoffdiagonalcolors(A.lmap)
end

function diagonalindices(A::SymmetricBlockMatrix, blockid)
    return A.diagonalindices[blockid]
end

function diagonalindices(
    A::M, blockid
) where {
    Z<:SymmetricBlockMatrix,
    T,
    M<:Union{LinearMaps.AdjointMap{T,Z},LinearMaps.TransposeMap{T,Z}},
}
    return diagonalindices(A.lmap, blockid)
end

function rowindices(A::Union{BlockSparseMatrix,SymmetricBlockMatrix}, blockid)
    return A.rowindices[blockid]
end

function rowindices(
    A::M, blockid
) where {
    Z<:Union{BlockSparseMatrix,SymmetricBlockMatrix},
    M<:Union{LinearMaps.AdjointMap{<:Any,Z},LinearMaps.TransposeMap{<:Any,Z}},
}
    return colindices(A.lmap, blockid)
end

function colindices(A::Union{BlockSparseMatrix,SymmetricBlockMatrix}, blockid)
    return A.colindices[blockid]
end

function colindices(
    A::M, blockid
) where {
    Z<:Union{BlockSparseMatrix,SymmetricBlockMatrix},
    M<:Union{LinearMaps.AdjointMap{<:Any,Z},LinearMaps.TransposeMap{<:Any,Z}},
}
    return rowindices(A.lmap, blockid)
end

function SparseArrays.nnz(
    A::M
) where {
    M<:Union{
        SymmetricBlockMatrix,
        LinearMaps.AdjointMap{<:Any,<:SymmetricBlockMatrix},
        LinearMaps.TransposeMap{<:Any,<:SymmetricBlockMatrix},
    },
}
    nonzeros = 0
    for offdiagonalid in eachoffdiagonalindex(A)
        nonzeros += 2 * _nnz(offdiagonal(A, offdiagonalid))
    end
    for diagonalid in eachdiagonalindex(A)
        nonzeros += _nnz(diagonal(A, diagonalid))
    end
    return nonzeros
end

function LinearMaps._unsafe_mul!(
    y::AbstractVector, A::M, x::AbstractVector, α::Number, β::Number
) where {
    Z<:SymmetricBlockMatrix,
    M<:Union{Z,LinearMaps.AdjointMap{<:Any,Z},LinearMaps.TransposeMap{<:Any,Z}},
}
    if iszero(β)
        fill!(y, zero(eltype(y)))
    elseif !isone(β)
        y .*= β
    end
    iszero(α) && return y

    for color in offdiagonalcolors(A)
        @tasks for blockid in color
            @set scheduler = BlockSparseMatrices.scheduler(A)
            LinearAlgebra.mul!(
                view(y, rowindices(A, blockid)),
                offdiagonal(A, blockid),
                view(x, colindices(A, blockid)),
                α,
                true,
            )
        end
    end

    for color in transposeoffdiagonalcolors(A)
        @tasks for blockid in color
            @set scheduler = BlockSparseMatrices.scheduler(A)
            LinearAlgebra.mul!(
                view(y, colindices(A, blockid)),
                transpose(offdiagonal(A, blockid)),
                view(x, rowindices(A, blockid)),
                α,
                true,
            )
        end
    end

    for color in diagonalcolors(A)
        @tasks for blockid in color
            @set scheduler = BlockSparseMatrices.scheduler(A)
            b = diagonal(A, blockid)
            LinearAlgebra.mul!(
                view(y, diagonalindices(A, blockid)),
                b,
                view(x, diagonalindices(A, blockid)),
                α,
                true,
            )
        end
    end

    return y
end
