from typing import Dict, Any, Optional, List, Tuple
from langchain_core.tools import tool
from bson import ObjectId
from datetime import datetime
import uuid

from database import profile_collection
from schemas.schemas import ProfileSchema


# ---- Constants ----
ARRAY_TYPES = ["education", "experience", "projects"]  # top-level array fields
SCALAR_TYPES = ["summary", "contact_information"]  # scalar replacements
SPECIAL_TYPES = ["technical_skills", "achievements"]  # custom handling

ALLOWED_DATA_TYPES = ['education', 'summary', 'technical_skills', 'experience', 'achievements', 'projects', 'contact_information']  # validate inputs

REQUIRED_FIELDS_BY_TYPE = {
    "education": ["institution", "location", "degree", "period"],
    "experience": ["title", "company", "location", "period", "responsibilities"],
    "projects": ["title", "technologies", "period", "description"],
}  # ensure required fields on add


# ---- Utilities ----
def _now() -> datetime:
    return datetime.utcnow()  # shared timestamp source

def _ensure_uids(profile_doc: Dict[str, Any]) -> Dict[str, Any]:
    changed = False
    for arr_key in ARRAY_TYPES:
        items = profile_doc.get(arr_key, []) or []
        for it in items:
            if not it.get("uid"):
                it["uid"] = str(uuid.uuid4())
                it["updated_at"] = _now()
                changed = True
    if changed:
        profile_collection.update_one(
            {"_id": profile_doc["_id"]},
            {"$set": {k: profile_doc.get(k, []) for k in ARRAY_TYPES}},
        )  # persist backfilled uids
    return profile_doc  # return updated doc


def _norm(s: Optional[str]) -> str:
    return (s or "").strip().lower()  # normalization helper


def _resolve_selector(doc: Dict[str, Any], base_type: str, selector: Optional[Dict[str, Any]]) -> Optional[Tuple[str, str]]:
    """
    Returns (array_field, uid) or None for ARRAY_TYPES; None for non-array types.
    """
    if base_type not in ARRAY_TYPES:
        return None  # only arrays need selector resolution
    arr = doc.get(base_type, []) or []
    if not arr:
        return None  # nothing to resolve

    # Direct uid match first
    if selector and selector.get("uid"):
        uid = selector["uid"]
        if any(it.get("uid") == uid for it in arr):
            return base_type, uid  # found direct match

    if not selector:
        return None  # no fuzzy criteria provided

    # Fuzzy match
    best_uid: Optional[str] = None
    best_score = -1
    for it in arr:
        score = 0
        if "degree" in selector and _norm(selector.get("degree")) == _norm(it.get("degree")):
            score += 2  # education match
        if "institution" in selector and _norm(selector.get("institution")) == _norm(it.get("institution")):
            score += 2  # education match
        if "title" in selector and _norm(selector.get("title")) == _norm(it.get("title")):
            score += 2  # experience/project title
        if "company" in selector and _norm(selector.get("company")) == _norm(it.get("company")):
            score += 2  # experience company
        if "period" in selector:
            psel = selector.get("period") or {}
            pit = it.get("period") or {}
            if _norm(psel.get("start_date")) == _norm(pit.get("start_date")):
                score += 1  # period start match
            if _norm(psel.get("end_date")) == _norm(pit.get("end_date")):
                score += 1  # period end match
        if score > best_score:
            best_score = score
            best_uid = it.get("uid")
    return (base_type, best_uid) if best_uid else None  # highest scoring match


def _normalize_string_list(values: Any) -> List[str]:
    if not isinstance(values, list):
        return []
    seen = set()
    out: List[str] = []
    for x in values:
        if isinstance(x, str):
            s = x.strip()
            if s and s not in seen:
                out.append(s)
                seen.add(s)
    return out  # de-duped, trimmed list

@tool
def propose_profile_changes(user_id: str, changes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Prepare a multi-change plan.
    - Validates adds: required fields presence; returns questions if missing.  # preflight validation
    - Backfills uid for new items.  # ensures stable selectors
    - Resolves selectors when possible.  # improves commit success
    Returns: { ok, plan: { changes: [...] }, questions?: [...] }  # contract
    """
    profile_doc = profile_collection.find_one({"user_id": ObjectId(user_id)})  # fetch doc
    if not profile_doc:
        return {"ok": False, "error": "Profile not found"}  # uniform error
    profile_doc = _ensure_uids(profile_doc)  # lazy migration for uids

    questions: List[str] = []
    plan_changes: List[Dict[str, Any]] = []

    for ch in changes:
        action = ch.get("action")
        data_type = ch.get("data_type")
        patch = ch.get("patch") or {"set": {}, "append": {}}
        set_patch = patch.get("set") or {}
        append_patch = patch.get("append") or {}
        selector = ch.get("selector")
        # Adds for arrays
        if action == "add" and data_type in ARRAY_TYPES:
            required = REQUIRED_FIELDS_BY_TYPE[data_type]  # gather required fields
            missing: List[str] = []
            period = set_patch.get("period")
            # Validate required fields
            for field in required:
                if field == "period":
                    if not (period and period.get("start_date")):
                        missing.append("period.start_date")  # enforce start_date
                elif field in {"technologies", "responsibilities", "description"}:
                    if not (set_patch.get(field) or append_patch.get(field)):
                        missing.append(field)  # require content presence
                else:
                    if not set_patch.get(field):
                        missing.append(field)  # required scalar
            if missing:
                questions.append(f"{data_type}: missing {', '.join(missing)}")  # collect questions

            # Ensure uid
            set_patch.setdefault("uid", str(uuid.uuid4()))  # assign uid if absent

            # Normalize list-like fields
            for lf in ("technologies", "responsibilities", "description"):
                if lf in set_patch:
                    set_patch[lf] = _normalize_string_list(set_patch[lf])  # cleanup lists

            plan_changes.append(
                {
                    "action": "add",
                    "data_type": data_type,
                    "selector": None,
                    "patch": {"set": set_patch, "append": append_patch},
                }
            )
            continue

        # Technical skills: merge categories
        if data_type == "technical_skills":
            plan_changes.append(
                {
                    "action": "update",
                    "data_type": "technical_skills",
                    "selector": None,
                    "patch": {"set": {}, "append": append_patch or set_patch},
                }
            )  # defer merge to commit
            continue

        # Achievements: treat as list append
        if data_type == "achievements":
            items: List[Any] = []
            if isinstance(append_patch, list):
                items = append_patch
            elif isinstance(set_patch, list):
                items = set_patch
            plan_changes.append(
                {
                    "action": "update",
                    "data_type": "achievements",
                    "selector": None,
                    "patch": {"set": {}, "append": items},
                }
            )  # use $addToSet/$each later
            continue

        # Scalar replacements
        if data_type in SCALAR_TYPES:
            plan_changes.append(
                {
                    "action": "update",
                    "data_type": data_type,
                    "selector": None,
                    "patch": {"set": set_patch, "append": {}},
                }
            )  # simple $set later
            continue

        # Array item updates and subfields (e.g., "experience", or "experience.responsibilities")
        base_type = (data_type or "").split(".")[0]  # derive base array
        resolved = _resolve_selector(profile_doc, base_type, selector)  # try resolve now
        plan_changes.append(
            {
                "action": "update",
                "data_type": data_type,
                "selector": {"uid": resolved} if resolved else (selector or {}),
                "patch": {"set": set_patch, "append": append_patch},
            }
        )  # carry selector forward

    out = {"ok": True, "plan": {"changes": plan_changes}}  # plan envelope
    if questions:
        out["questions"] = questions  # attach questions if any
    return out  # return plan


@tool
def commit_profile_changes(user_id: str, plan: Dict[str, Any]) -> Dict[str, Any]:
    """
    Apply atomic changes sequentially with non-destructive persistence.  # use targeted updates & merges
    """
    profile_doc = profile_collection.find_one({"user_id": ObjectId(user_id)})  # fetch doc
    if not profile_doc:
        return {"ok": False, "error": "Profile not found"}  # uniform error
    profile_doc = _ensure_uids(profile_doc)  # ensure stable ids
    profile_id = profile_doc["_id"]

    changes: List[Dict[str, Any]] = plan.get("changes", [])
    results: List[Dict[str, Any]] = []
    any_failed = False
    changes_made = []
    for ch in changes:
        try:
            data_type = ch.get("data_type")
            action = ch.get("action")
            selector = ch.get("selector") or {}
            patch = ch.get("patch") or {"set": {}, "append": {}}
            set_patch = patch.get("set") or {}
            append_patch = patch.get("append") or {}
            base_type = (data_type or "").split(".")[0]

            # Adds to arrays
            if action == "add" and base_type in ARRAY_TYPES:
                item = dict(set_patch)
                item["updated_at"] = _now()
                
                profile_collection.update_one({"_id": profile_id}, {"$push": {base_type: item}})  # push new item
                results.append({"change": ch, "ok": True})
                changes_made.append({base_type: item})
                continue

            # Scalar replacements
            if data_type in SCALAR_TYPES:
                update_fields = {f"{data_type}.{k}": v for k, v in set_patch.items()}
                profile_collection.update_one({"_id": profile_id}, {"$set": update_fields})  # $set field
                results.append({"change": ch, "ok": True})
                changes_made.append({data_type: set_patch})
                continue

            # Achievements append
            if data_type == "achievements":
                items: List[Any] = []
                if isinstance(append_patch, list):
                    items = append_patch
                elif isinstance(append_patch, dict) and "items" in append_patch:
                    items = append_patch["items"]
                profile_collection.update_one(
                    {"_id": profile_id},
                    {"$addToSet": {"achievements": {"$each": items}}},
                )  # idempotent add
                results.append({"change": ch, "ok": True})
                changes_made.append({"achievements": items})
                continue

            # Technical skills category-wise merge
            if data_type == "technical_skills":
                current = (profile_collection.find_one({"_id": profile_id}, {"technical_skills": 1}) or {}).get(
                    "technical_skills", {}
                ) or {}
                merged = dict(current)
                app = append_patch or {}
                for cat, skills in app.items():
                    merged.setdefault(cat, [])
                    existing = set(merged[cat])
                    for s in skills or []:
                        if s not in existing:
                            merged[cat].append(s)
                            existing.add(s)
                profile_collection.update_one({"_id": profile_id}, {"$set": {"technical_skills": merged}})  # merged set
                results.append({"change": ch, "ok": True})
                changes_made.append({"technical_skills": merged})
                continue

            # Array item updates and subfields
            resolved_uid = selector.get("uid") if selector else None
            if not resolved_uid:
                fresh = profile_collection.find_one({"_id": profile_id})  # re-resolve on latest doc
                r = _resolve_selector(fresh, base_type, selector)
                if r:
                    resolved_uid = r[1]
            if not resolved_uid:
                results.append({"change": ch, "ok": False, "error": "Could not resolve target item"})  # report failure
                any_failed = True
                continue

            array_field = base_type
            array_filters = [{"elem.uid": resolved_uid}]  # target element by uid
            update_ops: Dict[str, Any] = {}

            # Build $set document (including nested period)
            if set_patch:
                set_doc: Dict[str, Any] = {}
                for key, val in set_patch.items():
                    if key == "period" and isinstance(val, dict):
                        for subkey, subval in val.items():
                            set_doc[f"{array_field}.$[elem].period.{subkey}"] = subval  # nested period
                    else:
                        set_doc[f"{array_field}.$[elem].{key}"] = val  # scalar subfield
                set_doc[f"{array_field}.$[elem].updated_at"] = _now()  # bump timestamp
                update_ops["$set"] = set_doc  # attach $set

            # Append operations for list-like fields
            if append_patch:
                for k, items in append_patch.items():
                    if isinstance(items, list) and k in {"responsibilities", "technologies", "description"}:
                        update_ops.setdefault("$addToSet", {}).setdefault(
                            f"{array_field}.$[elem].{k}", {"$each": items}
                        )  # idempotent list merge

            # Execute update if any ops present
            if update_ops:
                profile_collection.update_one({"_id": profile_id}, update_ops, array_filters=array_filters)  # arrayFilters
                changes_made.append({"update_ops": update_ops, "array_filters": array_filters})
            results.append({"change": ch, "ok": True})  # treat empty patch as no-op success

        except Exception as e:
            any_failed = True
            results.append({"change": ch, "ok": False, "error": str(e)})  # capture exception

    updated = profile_collection.find_one({"_id": profile_id})  # read back updated doc
    # print("\n\nInside commit_profile_changes, updated profile:\n", updated)
    payload = ProfileSchema(**updated).model_dump(by_alias=True)  # serialize by alias
    if any_failed:
        return {"ok": False, "details": changes_made, "profile": payload}  # partial failure with details
    return {"ok": True, "details": changes_made, "profile": payload}  # success envelope