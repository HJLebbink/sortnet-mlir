// case.h turns a macro that the build script passes with -D into a type name and into a
// printed label, so that one trial source builds any config of the generated table.
#ifndef SORTNET_CUDA_CASE_H
#define SORTNET_CUDA_CASE_H

#define SORTNET_JOIN2(a, b) a##b
#define SORTNET_JOIN(a, b) SORTNET_JOIN2(a, b)
#define SORTNET_TEXT2(x) #x
#define SORTNET_TEXT(x) SORTNET_TEXT2(x)

// The generated network is the type <name>_t, its compare list is <name>_list, and the
// shared memory flags of its layers are <name>_cross.
#define NET_TYPE SORTNET_JOIN(NET_CASE, _t)
#define NET_NAME SORTNET_TEXT(NET_CASE)
#define NET_LIST SORTNET_JOIN(NET_CASE, _list)
#define NET_CROSS SORTNET_JOIN(NET_CASE, _cross)

// The label a trial without a generated network prints, from -DTRIAL_LABEL=<label>.
#define TRIAL_TEXT SORTNET_TEXT(TRIAL_LABEL)

#endif  // SORTNET_CUDA_CASE_H
