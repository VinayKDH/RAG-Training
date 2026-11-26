import { API } from '../constants.js';

let pending = null;

/** The advanced-lab catalog (strategies, scenarios, limits) is static: fetch it once per page load. */
export function loadAdvancedCatalog(api) {
  pending ??= api.get(API.ADV_CATALOG).catch((error) => {
    pending = null;
    throw error;
  });
  return pending;
}
