//===- Sortnet.h - The sortnet dialect ----------------------------*- C++
//-*-===//
//
// Declares the dialect, the attributes and the op that Sortnet.td defines.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_SORTNET_H
#define SORTNET_SORTNET_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "sortnet/SortnetDialect.h.inc"
#include "sortnet/SortnetEnums.h.inc"

#define GET_ATTRDEF_CLASSES
#include "sortnet/SortnetAttrs.h.inc"

#define GET_OP_CLASSES
#include "sortnet/SortnetOps.h.inc"

#endif // SORTNET_SORTNET_H
