#pragma once
#include "metal/abi/NemoChonk.h"

inline bool nemo_token_allowed(uint32_t id, uint32_t allow_mask) {
  if (id >= 1000u || (allow_mask & NEMO_ALLOW_ALL)) return true;
  if (id == 2u) return (allow_mask & NEMO_ALLOW_END) != 0u;
  if (id == 35u) return (allow_mask & NEMO_ALLOW_END_THINK) != 0u;
  if (id == 9u) return (allow_mask & NEMO_ALLOW_CALL) != 0u;
  if (id == 32u) return (allow_mask & NEMO_ALLOW_ARGS) != 0u;
  return false;
}
