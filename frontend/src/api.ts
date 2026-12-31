// Typed client for the FastAPI backend. Same origin; cookies carry the session.

export type Rating = "general" | "sensitive" | "questionable" | "explicit";
export const RATINGS: Rating[] = ["general", "sensitive", "questionable", "explicit"];

export type ImageItem = {
  id: number;
  path: string | null;
  width: number;
  height: number;
  rating: Rating;
  favorite: boolean;
  person_count: number;
  dup_group: string | null;
  missing: boolean;
  trashed?: boolean;
  size_bytes: number | null;
  format: string | null;
  media_kind?: "image" | "video";
  duration_ms?: number | null;
  series?: SeriesRef | null; // set on grid pages: the card shows "📑 3/12"
};

export type SearchPage = {
  items: ImageItem[];
  total: number;
  count_exact?: boolean;
  next_cursor: string | null;
  parsed_warnings: string[];
  seed: number | null;
};

export type TagRef = { id: number; name: string; category: string; source?: string | null };

export type DetectionItem = {
  id: number;
  image_id: number;
  x: number;
  y: number;
  w: number;
  h: number;
  status: "unassigned" | "suggested" | "confirmed" | "rejected" | "ignored";
  source: string | null;
  confidence: number | null;
  is_master?: boolean;
  detector: string | null;
  detector_score: number | null;
  character_tag_id: number | null;
  character: string | null;
  weak_label: string | null;
  cluster_id: number | null;
  has_embedding: boolean;
  frame_ms?: number | null;
};

export type ImageDetail = ImageItem & {
  tags: Record<string, TagRef[]>;
  suggested_tags: Record<string, TagRef[]>;
  detections: DetectionItem[];
  collections: string[];
  similar: number[];
  versions: number[];
  exif: Record<string, string>;
  paths: Array<{ path: string; client_path: string | null; flag: string; size_bytes: number; mtime: number; error: string | null }>;
  tag_model: string | null;
  detect_model: string | null;
  series?: SeriesRef | null;
};

/** The series a picture is in: its page (1-based) and how many pages there are. */
export type SeriesRef = { id: number; title: string; position: number; size: number };

/** One row of the series list: its first page is the cover. */
export type SeriesSummary = { id: number; title: string; kind: "auto" | "manual"; size: number; cover: ImageItem | null };
export type SeriesListPage = { total: number; offset: number; items: SeriesSummary[] };

export type SeriesCharacterRef = {
  id: number;
  name: string;
  display_name?: string | null;
  count: number;
};

export type SeriesDetail = {
  id: number;
  title: string;
  kind: "auto" | "manual";
  custom_order: boolean;
  size: number;
  images: ImageItem[];
  removed: ImageItem[];
  characters?: SeriesCharacterRef[];
};

export type ClusterItem = {
  id: number;
  size: number;
  image_count: number;
  state: "new" | "named" | "ignored";
  cohesion: number | null;
  suggested_name: string | null;
  suggested_score: number | null;
  review_needed: number;
  named_tag_id: number | null;
  named_tag: string | null;
  samples: Array<{ detection_id: number; image_id: number }>;
  sample_image_ids: number[];
};

export type ClusterDetail = ClusterItem & { detections: DetectionItem[] };

export type InboxItem = {
  detection: DetectionItem;
  image: ImageItem;
  cluster: ClusterItem | null;
  candidates: Array<{ id: number; name: string; confidence: number }>;
};

export type Suggestion = {
  name: string;
  category: string;
  usage: number;
  prefix: string;
  alias_of?: string;
};

export type Config = {
  version: string;
  auth_mode: "none" | "password" | "proxy-header";
  needs_setup: boolean;
  library?: LibraryBrief;
  safe_mode_default: boolean;
  safe_rating_ceiling: Rating;
  safe_mode_style: "hide" | "blur";
  thumb_size: number;
  preview_size: number;
  inbox_min_size: number;
  sorts: string[];
  tag_categories: string[];
};

/** Where the pictures are (Setup screen, Settings -> Library, the offline banner). */
export type LibraryKind = "smb" | "nfs" | "folder" | "docker";
export type LibraryStateName = "online" | "offline" | "connecting" | "unconfigured";
export type LibraryState = {
  state: LibraryStateName;
  managed: boolean;
  kind?: string | null;
  source?: string;
  since?: string | null;
  error?: string | null;
  empty?: boolean;
  retry_in?: number;
};
export type LibraryBrief = { state: LibraryStateName; managed: boolean; since: string | null; needs_setup: boolean };
export type LibraryConfig = {
  kind: LibraryKind;
  mode: "ro" | "rw";
  host?: string;
  share?: string;
  version?: string;
  username?: string;
  export?: string;
  folder?: string;
  url?: string;
  has_password?: boolean;
};
export type SetupPage = {
  managed: boolean;
  config: LibraryConfig | null;
  state: LibraryState;
  worker: string | null;
  needs_setup: boolean;
  host_folders: boolean;
  mounted_at: string;
  smb_versions: string[];
  nfs_versions: string[];
};
export type LocationTest = { ok: boolean; error: string | null; sample?: string[]; count?: number };
export type HostFolders = { under: string; parent: string | null; path: string; folders: string[] };

export type Job = {
  id: number;
  type: string;
  status: string;
  priority: number;
  attempts: number;
  max_attempts: number;
  error: string | null;
  progress_done: number;
  progress_total: number;
  eta_seconds: number | null;
  created_at: string | null;
  started_at: string | null;
  finished_at: string | null;
};

export type Character = {
  id: number;
  name: string;
  display_name: string | null;
  count: number;
  series: number | null;
  sample_image_ids: number[];
};

export type TagRow = {
  id: number;
  name: string;
  category: string;
  display_name: string | null;
  series_tag_id: number | null;
  total: number;
  confirmed: number;
  suggested: number;
};

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

// Fired on any 401 so the shell can show the login page instead of broken screens.
export const authEvents = new EventTarget();

/**
 * Server paths are written "/api/..." in the code but requested relative to the page, so the
 * board also works under a sub-path behind a reverse proxy (https://nas/artwork/).
 */
export const url = (path: string) => path.replace(/^\//, "");

export async function api<T>(path: string, init?: RequestInit & { json?: unknown }): Promise<T> {
  const { json, ...rest } = init ?? {};
  const response = await fetch(url(path), {
    credentials: "same-origin",
    ...rest,
    headers: {
      "X-Requested-With": "ArtworkBoard",
      ...(json !== undefined ? { "Content-Type": "application/json" } : {}),
      ...rest.headers,
    },
    body: json !== undefined ? JSON.stringify(json) : rest.body,
  });
  if (response.status === 401) authEvents.dispatchEvent(new Event("unauthorized"));
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const detail =
      typeof body.detail === "string"
        ? body.detail
        : body.detail !== undefined && body.detail !== null
          ? JSON.stringify(body.detail)
          : "";
    throw new ApiError(response.status, detail || `${response.status} ${response.statusText}`);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

export const post = <T>(path: string, json?: unknown) => api<T>(path, { method: "POST", json: json ?? {} });
export const del = <T>(path: string) => api<T>(path, { method: "DELETE" });
export const put = <T>(path: string, json: unknown) => api<T>(path, { method: "PUT", json });
export const patch = <T>(path: string, json: unknown) => api<T>(path, { method: "PATCH", json });

let _thumbSize = 256;
let _previewSize = 1280;

export function setThumbSizes(thumbSize?: number, previewSize?: number) {
  if (thumbSize && thumbSize > 0) _thumbSize = thumbSize;
  if (previewSize && previewSize > 0) _previewSize = previewSize;
}

export const thumbUrl = (id: number, size = _thumbSize) => url(`/thumbs/${id}/${size}`);
export const previewUrl = (id: number) => url(`/thumbs/${id}/${_previewSize}`);
export const cropUrl = (imageId: number, detectionId: number, size = 224) =>
  url(`/thumbs/${imageId}/crop/${detectionId}?size=${size}`);
export const fileUrl = (id: number, download = false) => url(`/api/images/${id}/file${download ? "?download=true" : ""}`);

export const pretty = (name: string) => name.replaceAll("_", " ");

/** Copy text; falls back to execCommand because navigator.clipboard needs HTTPS or localhost. */
export async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // fall through to the legacy path
  }
  const area = document.createElement("textarea");
  area.value = text;
  area.setAttribute("readonly", "");
  area.style.position = "fixed";
  area.style.opacity = "0";
  document.body.appendChild(area);
  area.select();
  try {
    return document.execCommand("copy");
  } finally {
    area.remove();
  }
}

export function ratingAbove(rating: Rating, ceiling: Rating): boolean {
  return RATINGS.indexOf(rating) > RATINGS.indexOf(ceiling);
}

export function formatBytes(n: number | null | undefined): string {
  if (!n) return "—";
  const units = ["B", "KB", "MB", "GB"];
  let i = 0;
  let v = n;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i++;
  }
  return `${v.toFixed(v >= 10 || i === 0 ? 0 : 1)} ${units[i]}`;
}

/** 83000 -> "1:23", 3723000 -> "1:02:03" (video lengths and timestamps). */
export function formatDuration(ms: number | null | undefined): string {
  const total = Math.max(0, Math.round((ms ?? 0) / 1000));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = String(total % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${s}` : `${m}:${s}`;
}

export function formatEta(hours: number | null | undefined): string {
  if (hours == null) return "";
  if (hours < 1) return `~${Math.max(1, Math.round(hours * 60))} min left`;
  if (hours < 48) return `~${hours.toFixed(1)} h left`;
  return `~${(hours / 24).toFixed(1)} days left`;
}
