// case.h turns a -D macro of build.ps1 into a type name and a printed label. One
// trial source therefore builds any config of the generated table: -DNET_CASE=<name>
// names a generated network, and -DKEYS_N=<n> with -DTRIAL_LABEL=<label> names the size
// and the row of a trial without a generated network.
#ifndef SORTNET_CUDA_CASE_H
#define SORTNET_CUDA_CASE_H

#if !defined(NET_CASE) && !(defined(KEYS_N) && defined(TRIAL_LABEL))
#error "build.ps1 names the case of a trial"
#endif

#define SORTNET_JOIN2(a, b) a##b
#define SORTNET_JOIN(a, b) SORTNET_JOIN2(a, b)
#define SORTNET_TEXT2(x) #x
#define SORTNET_TEXT(x) SORTNET_TEXT2(x)

// The generated network of one name is the type <name>_t. The compare list of the
// network is <name>_list, and the shared memory flags of the layers of the network
// are <name>_cross.
#define NET_TYPE SORTNET_JOIN(NET_CASE, _t)
#define NET_NAME SORTNET_TEXT(NET_CASE)
#define NET_LIST SORTNET_JOIN(NET_CASE, _list)
#define NET_CROSS SORTNET_JOIN(NET_CASE, _cross)

// The label a trial without a generated network prints.
#define TRIAL_TEXT SORTNET_TEXT(TRIAL_LABEL)

#endif  // SORTNET_CUDA_CASE_H
