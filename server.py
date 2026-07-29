"""
Canvas MCP Server (Read-Only)
=============================
Full-featured Canvas LMS access — never open Canvas UI again.

Design principles:
- Current-semester aware: auto-detects active courses
- Full content access: files, attachments, syllabus, announcements, assignments
- Two-phase loading: list (cheap) -> full content (on demand)
- Singleton HTTP client with retry + rate-limit awareness
- Auto-pagination for large result sets

Setup:
 1. Set CANVAS_TOKEN and CANVAS_BASE_URL in .env
 2. Start this server via MCP

Tools:
 Core:
 - get_my_courses: Current semester courses (auto-detected)
 - get_todo: Canvas-computed todo list
 - get_all_upcoming: Assignments due soon, all courses
 - get_all_grades: Grades for all active courses

 Content:
 - get_course(course_id): Full course details + syllabus
 - get_assignments(course_id): All assignments with descriptions
 - get_assignment(course_id, assignment_id): Single assignment + attachments
 - get_announcements(course_id): Announcements list
 - get_announcement(course_id, announcement_id): Full announcement
 - get_discussions(course_id): All discussion topics
 - get_discussion(course_id, discussion_id): Full discussion
 - get_quizzes(course_id): All quizzes with metadata
 - get_quiz(course_id, quiz_id): Single quiz details
 - get_calendar_events(course_id): Course calendar events
 - get_rubrics(course_id): All rubrics
 - get_rubric(course_id, rubric_id): Full rubric with criteria

 Files:
 - get_files(course_id): List course files
 - get_file(file_id): File metadata + download URL

 Modules:
 - get_modules(course_id): Module structure
 - get_module_items(course_id, module_id): Items within a module
 - get_page(course_id, page_url): Page content with embedded file links

 Submissions:
 - get_submission(course_id, assignment_id): Your submission + feedback

 Aggregator:
 - get_full_course_context(course_id): EVERYTHING for a course in one call
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import sys
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

# ============================================================================
# Configuration
# ============================================================================

load_dotenv(Path(__file__).parent / ".env")
load_dotenv(Path(__file__).parent.parent.parent / ".env")

TOKEN = os.getenv("CANVAS_TOKEN")
BASE_URL = os.getenv("CANVAS_BASE_URL", "https://northeastern.instructure.com")

if not TOKEN:
    raise ValueError("CANVAS_TOKEN not set in .env")

# ============================================================================
# Logging
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
log = logging.getLogger(__name__)

# ============================================================================
# MCP Server
# ============================================================================

mcp = FastMCP("canvas")

# ============================================================================
# Dataclasses (Structured Responses)
# ============================================================================


@dataclass
class CourseSummary:
    """Lightweight course representation."""
    id: int
    name: str
    code: str
    term: str | None = None


@dataclass
class AssignmentSummary:
    """Assignment for list views."""
    id: int
    name: str
    due_at: str | None
    points_possible: float | None
    course_name: str | None = None
    html_url: str | None = None


@dataclass
class AssignmentFull:
    """Complete assignment with description."""
    id: int
    name: str
    description: str | None
    due_at: str | None
    points_possible: float | None
    submission_types: list[str]
    html_url: str | None
    attachments: list[dict]


@dataclass
class AnnouncementSummary:
    """Announcement for list views."""
    id: int
    title: str
    posted_at: str | None
    author: str | None


@dataclass
class AnnouncementFull:
    """Complete announcement with body."""
    id: int
    title: str
    message: str
    posted_at: str | None
    author: str | None
    attachments: list[dict]


@dataclass
class DiscussionSummary:
    """Discussion topic for list views."""
    id: int
    title: str
    posted_at: str | None
    author: str | None
    discussion_type: str | None
    due_at: str | None
    points_possible: float | None


@dataclass
class DiscussionFull:
    """Complete discussion with message body."""
    id: int
    title: str
    message: str
    posted_at: str | None
    author: str | None
    discussion_type: str | None
    due_at: str | None
    points_possible: float | None
    attachments: list[dict]


@dataclass
class QuizSummary:
    """Quiz for list views."""
    id: int
    title: str
    due_at: str | None
    points_possible: float | None
    time_limit: int | None  # minutes
    question_count: int | None
    quiz_type: str | None
    html_url: str | None


@dataclass
class FileSummary:
    """File metadata."""
    id: int
    display_name: str
    size: int
    content_type: str | None
    url: str
    folder_path: str | None = None


@dataclass
class GradeSummary:
    """Grade for a course."""
    course_id: int
    course_name: str
    current_score: float | None
    current_grade: str | None


# ============================================================================
# HTTP Client (Singleton with Connection Pooling)
# ============================================================================

_client: httpx.AsyncClient | None = None


async def get_client() -> httpx.AsyncClient:
    """Get or create singleton HTTP client."""
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            base_url=f"{BASE_URL}/api/v1",
            headers={"Authorization": f"Bearer {TOKEN}"},
            timeout=30.0,
            follow_redirects=True,
        )
        log.info("Canvas HTTP client initialized")
    return _client


# ============================================================================
# API Helpers (Retry + Rate Limit Awareness)
# ============================================================================


def _parse_link_header(link_header: str) -> dict[str, str]:
    """Parse Link header into {rel: url} dict."""
    links = {}
    if not link_header:
        return links

    for part in link_header.split(","):
        match = re.match(r'<([^>]+)>;\s*rel="([^"]+)"', part.strip())
        if match:
            links[match.group(2)] = match.group(1)
    return links


async def api(endpoint: str, params: dict | None = None, max_retries: int = 3) -> Any:
    """
    Make API request with retry and rate-limit handling.

    Args:
        endpoint: API endpoint (e.g., "/courses")
        params: Query parameters
        max_retries: Max retry attempts on rate limit

    Returns:
        JSON response
    """
    client = await get_client()

    for attempt in range(max_retries):
        try:
            resp = await client.get(endpoint, params=params)

            # Check rate limit remaining
            remaining = resp.headers.get("X-Rate-Limit-Remaining")
            if remaining and float(remaining) < 50:
                log.warning(f"Rate limit low: {remaining} remaining")
                await asyncio.sleep(0.5)

            # Handle rate limit exceeded
            if resp.status_code == 429:
                wait = 2 ** attempt
                log.warning(f"Rate limited, waiting {wait}s")
                await asyncio.sleep(wait)
                continue

            resp.raise_for_status()
            return resp.json()

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429 and attempt < max_retries - 1:
                await asyncio.sleep(2 ** attempt)
                continue
            raise

    raise Exception(f"API request failed after {max_retries} attempts")


async def paginate(endpoint: str, params: dict | None = None, limit: int = 100) -> AsyncIterator[dict]:
    """
    Async generator that handles Canvas pagination automatically.

    Args:
        endpoint: API endpoint
        params: Initial query parameters
        limit: Max items to yield (default 100)

    Yields:
        Individual items from paginated response
    """
    client = await get_client()
    params = params or {}
    params.setdefault("per_page", 50)

    url = endpoint
    count = 0

    while url and count < limit:
        resp = await client.get(url, params=params if url == endpoint else None)
        resp.raise_for_status()

        for item in resp.json():
            yield item
            count += 1
            if count >= limit:
                return

        # Get next page URL from Link header
        links = _parse_link_header(resp.headers.get("Link", ""))
        url = links.get("next")


# ============================================================================
# Parsing Helpers
# ============================================================================


def _strip_html(html: str | None) -> str:
    """Convert HTML to plain text."""
    if not html:
        return ""

    text = re.sub(r"<style[^>]*>.*?</style>", "", html, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<script[^>]*>.*?</script>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</p>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</div>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</li>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("&nbsp;", " ").replace("&amp;", "&")
    text = text.replace("&lt;", "<").replace("&gt;", ">")
    text = text.replace("&quot;", '"').replace("&#39;", "'")
    text = re.sub(r"\n\s*\n", "\n\n", text)
    return text.strip()


def _is_current_course(course: dict) -> bool:
    """Check if course is from current semester."""
    term = course.get("term", {})
    term_name = term.get("name", "") if term else ""

    current_patterns = ["2026", "202630", "Spring 2026"]

    if any(p in term_name for p in current_patterns):
        return True

    code = course.get("course_code", "")
    if "202630" in code:
        return True

    end_at = course.get("end_at")
    if end_at:
        try:
            end = datetime.fromisoformat(end_at.replace("Z", "+00:00"))
            now = datetime.now(timezone.utc)
            if end > now:
                start_at = course.get("start_at")
                if start_at:
                    start = datetime.fromisoformat(start_at.replace("Z", "+00:00"))
                    days_since_start = (now - start).days
                    if -30 <= days_since_start <= 60:
                        return True
        except (ValueError, TypeError):
            pass

    return False


def _extract_attachments(obj: dict) -> list[dict]:
    """Extract attachment info from Canvas object."""
    attachments = []
    for att in obj.get("attachments", []):
        attachments.append({
            "id": att.get("id"),
            "display_name": att.get("display_name"),
            "url": att.get("url"),
            "size": att.get("size"),
            "content_type": att.get("content-type"),
        })
    return attachments


# ============================================================================
# MCP Tools - Core
# ============================================================================


@mcp.tool()
async def get_my_courses() -> dict:
    """
    Get current semester courses (auto-detected as active).

    Returns:
        {"courses": [{id, name, code, term}, ...], "count": N}
    """
    courses = []

    async for course in paginate("/courses", {"enrollment_state": "active", "include[]": "term"}):
        if "name" not in course:
            continue
        if not _is_current_course(course):
            continue

        courses.append(asdict(CourseSummary(
            id=course["id"],
            name=course["name"],
            code=course.get("course_code", ""),
            term=course.get("term", {}).get("name") if course.get("term") else None,
        )))

    return {"courses": courses, "count": len(courses)}


@mcp.tool()
async def get_todo() -> dict:
    """
    Get Canvas-computed todo items (assignments needing action).

    Returns:
        {"items": [{type, assignment_name, course_id, due_at, ...}, ...], "count": N}
    """
    items = await api("/users/self/todo")

    result = []
    for item in items:
        assignment = item.get("assignment", {})
        result.append({
            "type": item.get("type"),
            "assignment_id": assignment.get("id"),
            "assignment_name": assignment.get("name"),
            "course_id": item.get("course_id"),
            "due_at": assignment.get("due_at"),
            "points_possible": assignment.get("points_possible"),
            "html_url": assignment.get("html_url"),
        })

    return {"items": result, "count": len(result)}


@mcp.tool()
async def get_all_upcoming(days: int = 14) -> dict:
    """
    Get upcoming assignments across all active courses.

    Args:
        days: How many days ahead to look (default 14)

    Returns:
        {"assignments": [{id, name, due_at, course_name, ...}, ...], "count": N}
    """
    now = datetime.now(timezone.utc)
    cutoff = now.isoformat()

    courses_resp = await get_my_courses()
    courses = {c["id"]: c["name"] for c in courses_resp["courses"]}

    semaphore = asyncio.Semaphore(5)
    all_assignments: list[dict] = []

    async def fetch_course_assignments(course_id: int, course_name: str):
        async with semaphore:
            try:
                assignments = await api(
                    f"/courses/{course_id}/assignments",
                    {"per_page": 50, "order_by": "due_at"}
                )
                for a in assignments:
                    due = a.get("due_at")
                    if due and due > cutoff:
                        all_assignments.append(asdict(AssignmentSummary(
                            id=a["id"],
                            name=a["name"],
                            due_at=due,
                            points_possible=a.get("points_possible"),
                            course_name=course_name,
                            html_url=a.get("html_url"),
                        )))
            except Exception as e:
                log.warning(f"Failed to fetch assignments for course {course_id}: {e}")

    await asyncio.gather(*[
        fetch_course_assignments(cid, cname) for cid, cname in courses.items()
    ])

    all_assignments.sort(key=lambda a: a["due_at"])
    return {"assignments": all_assignments[:30], "count": len(all_assignments[:30])}


@mcp.tool()
async def get_all_grades() -> dict:
    """
    Get grades for all active courses.

    Returns:
        {"grades": [{course_id, course_name, current_score, current_grade}, ...], "count": N}
    """
    grades = []

    async for enrollment in paginate(
        "/users/self/enrollments",
        {"type[]": "StudentEnrollment", "state[]": "active", "include[]": "course"}
    ):
        course = enrollment.get("course", {})
        if not course.get("name"):
            continue

        grade_info = enrollment.get("grades", {})
        grades.append(asdict(GradeSummary(
            course_id=course.get("id", 0),
            course_name=course.get("name", ""),
            current_score=grade_info.get("current_score"),
            current_grade=grade_info.get("current_grade"),
        )))

    return {"grades": grades, "count": len(grades)}


# ============================================================================
# MCP Tools - Content
# ============================================================================


@mcp.tool()
async def get_course(course_id: int) -> dict:
    """
    Get full course details including syllabus.

    Args:
        course_id: Canvas course ID

    Returns:
        {id, name, code, term, syllabus, description, start_at, end_at, ...}
    """
    course = await api(
        f"/courses/{course_id}",
        {"include[]": ["term", "syllabus_body", "total_scores"]}
    )

    return {
        "id": course.get("id"),
        "name": course.get("name"),
        "code": course.get("course_code"),
        "term": course.get("term", {}).get("name") if course.get("term") else None,
        "syllabus": _strip_html(course.get("syllabus_body")),
        "start_at": course.get("start_at"),
        "end_at": course.get("end_at"),
        "time_zone": course.get("time_zone"),
        "html_url": course.get("html_url"),
    }


@mcp.tool()
async def get_assignments(course_id: int) -> dict:
    """
    Get all assignments for a course.

    Args:
        course_id: Canvas course ID

    Returns:
        {"assignments": [{id, name, due_at, points_possible, ...}, ...], "count": N}
    """
    assignments = []

    async for a in paginate(
        f"/courses/{course_id}/assignments",
        {"order_by": "due_at", "include[]": "submission"}
    ):
        assignments.append({
            "id": a["id"],
            "name": a.get("name"),
            "due_at": a.get("due_at"),
            "points_possible": a.get("points_possible"),
            "submission_types": a.get("submission_types", []),
            "html_url": a.get("html_url"),
            "has_submitted": a.get("submission", {}).get("workflow_state") != "unsubmitted"
            if a.get("submission") else False,
        })

    return {"assignments": assignments, "count": len(assignments)}


@mcp.tool()
async def get_assignment(course_id: int, assignment_id: int) -> dict:
    """
    Get a single assignment with full description and attachments.

    Args:
        course_id: Canvas course ID
        assignment_id: Canvas assignment ID

    Returns:
        {id, name, description, due_at, points_possible, submission_types, attachments, ...}
    """
    a = await api(f"/courses/{course_id}/assignments/{assignment_id}")

    return asdict(AssignmentFull(
        id=a["id"],
        name=a.get("name", ""),
        description=_strip_html(a.get("description")),
        due_at=a.get("due_at"),
        points_possible=a.get("points_possible"),
        submission_types=a.get("submission_types", []),
        html_url=a.get("html_url"),
        attachments=_extract_attachments(a),
    ))


@mcp.tool()
async def get_announcements(course_id: int) -> dict:
    """
    Get announcements for a course (list view).

    Args:
        course_id: Canvas course ID

    Returns:
        {"announcements": [{id, title, posted_at, author}, ...], "count": N}
    """
    items = await api(
        "/announcements",
        {"context_codes[]": f"course_{course_id}", "per_page": 50}
    )

    announcements = []
    for a in items:
        announcements.append(asdict(AnnouncementSummary(
            id=a["id"],
            title=a.get("title", ""),
            posted_at=a.get("posted_at"),
            author=a.get("author", {}).get("display_name") if a.get("author") else None,
        )))

    return {"announcements": announcements, "count": len(announcements)}


@mcp.tool()
async def get_announcement(course_id: int, announcement_id: int) -> dict:
    """
    Get a single announcement with full body.

    Args:
        course_id: Canvas course ID
        announcement_id: Canvas announcement (discussion topic) ID

    Returns:
        {id, title, message, posted_at, author, attachments}
    """
    a = await api(f"/courses/{course_id}/discussion_topics/{announcement_id}")

    return asdict(AnnouncementFull(
        id=a["id"],
        title=a.get("title", ""),
        message=_strip_html(a.get("message")),
        posted_at=a.get("posted_at"),
        author=a.get("author", {}).get("display_name") if a.get("author") else None,
        attachments=_extract_attachments(a),
    ))


@mcp.tool()
async def get_discussions(course_id: int) -> dict:
    """
    Get all discussion topics for a course.

    Args:
        course_id: Canvas course ID

    Returns:
        {"discussions": [{id, title, posted_at, author, ...}, ...], "count": N}
    """
    discussions = []

    async for d in paginate(f"/courses/{course_id}/discussion_topics"):
        if d.get("announcement"):
            continue  # Skip announcements, they have their own endpoint

        discussions.append(asdict(DiscussionSummary(
            id=d["id"],
            title=d.get("title", ""),
            posted_at=d.get("posted_at"),
            author=d.get("author", {}).get("display_name") if d.get("author") else None,
            discussion_type=d.get("discussion_type"),
            due_at=d.get("assignment", {}).get("due_at") if d.get("assignment") else None,
            points_possible=d.get("assignment", {}).get("points_possible") if d.get("assignment") else None,
        )))

    return {"discussions": discussions, "count": len(discussions)}


@mcp.tool()
async def get_discussion(course_id: int, discussion_id: int) -> dict:
    """
    Get a single discussion topic with full message body.

    Args:
        course_id: Canvas course ID
        discussion_id: Canvas discussion topic ID

    Returns:
        {id, title, message, posted_at, author, attachments, ...}
    """
    d = await api(f"/courses/{course_id}/discussion_topics/{discussion_id}")

    return asdict(DiscussionFull(
        id=d["id"],
        title=d.get("title", ""),
        message=_strip_html(d.get("message")),
        posted_at=d.get("posted_at"),
        author=d.get("author", {}).get("display_name") if d.get("author") else None,
        discussion_type=d.get("discussion_type"),
        due_at=d.get("assignment", {}).get("due_at") if d.get("assignment") else None,
        points_possible=d.get("assignment", {}).get("points_possible") if d.get("assignment") else None,
        attachments=_extract_attachments(d),
    ))


@mcp.tool()
async def get_quizzes(course_id: int) -> dict:
    """
    Get all quizzes for a course.

    Args:
        course_id: Canvas course ID

    Returns:
        {"quizzes": [{id, title, due_at, points_possible, time_limit, ...}, ...], "count": N}
    """
    quizzes = []

    async for q in paginate(f"/courses/{course_id}/quizzes"):
        quizzes.append(asdict(QuizSummary(
            id=q["id"],
            title=q.get("title", ""),
            due_at=q.get("due_at"),
            points_possible=q.get("points_possible"),
            time_limit=q.get("time_limit"),
            question_count=q.get("question_count"),
            quiz_type=q.get("quiz_type"),
            html_url=q.get("html_url"),
        )))

    return {"quizzes": quizzes, "count": len(quizzes)}


@mcp.tool()
async def get_quiz(course_id: int, quiz_id: int) -> dict:
    """
    Get a single quiz with full details.

    Args:
        course_id: Canvas course ID
        quiz_id: Canvas quiz ID

    Returns:
        {id, title, description, due_at, points_possible, time_limit, question_count, ...}
    """
    q = await api(f"/courses/{course_id}/quizzes/{quiz_id}")

    return {
        "id": q["id"],
        "title": q.get("title", ""),
        "description": _strip_html(q.get("description")),
        "due_at": q.get("due_at"),
        "points_possible": q.get("points_possible"),
        "time_limit": q.get("time_limit"),
        "question_count": q.get("question_count"),
        "quiz_type": q.get("quiz_type"),
        "allowed_attempts": q.get("allowed_attempts"),
        "shuffle_answers": q.get("shuffle_answers"),
        "html_url": q.get("html_url"),
    }


@mcp.tool()
async def get_calendar_events(course_id: int) -> dict:
    """
    Get calendar events for a course.

    Args:
        course_id: Canvas course ID

    Returns:
        {"events": [{id, title, start_at, end_at, description, ...}, ...], "count": N}
    """
    events = []

    async for e in paginate(
        "/calendar_events",
        {"context_codes[]": f"course_{course_id}", "type": "event"}
    ):
        events.append({
            "id": e.get("id"),
            "title": e.get("title", ""),
            "start_at": e.get("start_at"),
            "end_at": e.get("end_at"),
            "description": _strip_html(e.get("description")),
            "location_name": e.get("location_name"),
            "html_url": e.get("html_url"),
        })

    return {"events": events, "count": len(events)}


@mcp.tool()
async def get_rubrics(course_id: int) -> dict:
    """
    Get all rubrics for a course.

    Args:
        course_id: Canvas course ID

    Returns:
        {"rubrics": [{id, title, points_possible, ...}, ...], "count": N}
    """
    rubrics = []

    async for r in paginate(f"/courses/{course_id}/rubrics"):
        rubrics.append({
            "id": r["id"],
            "title": r.get("title", ""),
            "points_possible": r.get("points_possible"),
            "rubric_type": r.get("rubric_type"),
        })

    return {"rubrics": rubrics, "count": len(rubrics)}


@mcp.tool()
async def get_rubric(course_id: int, rubric_id: int) -> dict:
    """
    Get a single rubric with full criteria.

    Args:
        course_id: Canvas course ID
        rubric_id: Canvas rubric ID

    Returns:
        {id, title, points_possible, criteria: [{description, points, ratings}, ...]}
    """
    r = await api(
        f"/courses/{course_id}/rubrics/{rubric_id}",
        {"include[]": "associations"}
    )

    criteria = []
    for c in r.get("data", []):
        ratings = []
        for rating in c.get("ratings", []):
            ratings.append({
                "description": rating.get("description"),
                "points": rating.get("points"),
            })
        criteria.append({
            "id": c.get("id"),
            "description": c.get("description"),
            "long_description": c.get("long_description"),
            "points": c.get("points"),
            "ratings": ratings,
        })

    return {
        "id": r["id"],
        "title": r.get("title", ""),
        "points_possible": r.get("points_possible"),
        "criteria": criteria,
    }


# ============================================================================
# MCP Tools - Files
# ============================================================================


@mcp.tool()
async def get_files(course_id: int) -> dict:
    """
    List all files in a course.

    Args:
        course_id: Canvas course ID

    Returns:
        {"files": [{id, display_name, size, content_type, url}, ...], "count": N}
    """
    files = []

    async for f in paginate(f"/courses/{course_id}/files", {"sort": "updated_at", "order": "desc"}):
        files.append(asdict(FileSummary(
            id=f["id"],
            display_name=f.get("display_name", ""),
            size=f.get("size", 0),
            content_type=f.get("content-type"),
            url=f.get("url", ""),
            folder_path=f.get("folder", {}).get("full_name") if f.get("folder") else None,
        )))

    return {"files": files, "count": len(files)}


@mcp.tool()
async def get_file(file_id: int) -> dict:
    """
    Get file metadata and download URL.

    Args:
        file_id: Canvas file ID

    Returns:
        {id, display_name, size, content_type, url, created_at, updated_at}
    """
    f = await api(f"/files/{file_id}")

    return {
        "id": f["id"],
        "display_name": f.get("display_name", ""),
        "filename": f.get("filename"),
        "size": f.get("size"),
        "content_type": f.get("content-type"),
        "url": f.get("url"),
        "created_at": f.get("created_at"),
        "updated_at": f.get("updated_at"),
    }


# ============================================================================
# MCP Tools - Modules
# ============================================================================


@mcp.tool()
async def get_modules(course_id: int) -> dict:
    """
    Get module structure for a course.

    Args:
        course_id: Canvas course ID

    Returns:
        {"modules": [{id, name, position, items_count, state}, ...], "count": N}
    """
    modules = []

    async for m in paginate(f"/courses/{course_id}/modules"):
        modules.append({
            "id": m["id"],
            "name": m.get("name", ""),
            "position": m.get("position"),
            "items_count": m.get("items_count"),
            "state": m.get("state"),
            "completed_at": m.get("completed_at"),
        })

    return {"modules": modules, "count": len(modules)}


@mcp.tool()
async def get_module_items(course_id: int, module_id: int) -> dict:
    """
    Get items within a module.

    Args:
        course_id: Canvas course ID
        module_id: Canvas module ID

    Returns:
        {"items": [{id, title, type, content_id, html_url, ...}, ...], "count": N}
    """
    items = []

    async for item in paginate(f"/courses/{course_id}/modules/{module_id}/items"):
        items.append({
            "id": item["id"],
            "title": item.get("title", ""),
            "type": item.get("type"),
            "content_id": item.get("content_id"),
            "html_url": item.get("html_url"),
            "page_url": item.get("page_url"),
            "external_url": item.get("external_url"),
            "position": item.get("position"),
            "completion_requirement": item.get("completion_requirement"),
        })

    return {"items": items, "count": len(items)}


@mcp.tool()
async def get_page(course_id: int, page_url: str) -> dict:
    """
    Get a wiki page's content with embedded file links.

    Args:
        course_id: Canvas course ID
        page_url: Page URL slug (e.g., "syllabus" or "week-1-notes")

    Returns:
        {title, body, created_at, updated_at}
    """
    p = await api(f"/courses/{course_id}/pages/{page_url}")

    return {
        "title": p.get("title", ""),
        "body": _strip_html(p.get("body")),
        "created_at": p.get("created_at"),
        "updated_at": p.get("updated_at"),
        "html_url": p.get("html_url"),
    }


# ============================================================================
# MCP Tools - Submissions
# ============================================================================


@mcp.tool()
async def get_submission(course_id: int, assignment_id: int) -> dict:
    """
    Get your submission for an assignment, including feedback and comments.

    Args:
        course_id: Canvas course ID
        assignment_id: Canvas assignment ID

    Returns:
        {id, score, grade, submitted_at, workflow_state, comments, attachments, ...}
    """
    s = await api(
        f"/courses/{course_id}/assignments/{assignment_id}/submissions/self",
        {"include[]": ["submission_comments", "rubric_assessment"]}
    )

    comments = []
    for c in s.get("submission_comments", []):
        comments.append({
            "author": c.get("author_name"),
            "comment": c.get("comment"),
            "created_at": c.get("created_at"),
        })

    rubric_assessment = {}
    for criterion_id, assessment in (s.get("rubric_assessment") or {}).items():
        rubric_assessment[criterion_id] = {
            "points": assessment.get("points"),
            "comments": assessment.get("comments"),
            "rating_id": assessment.get("rating_id"),
        }

    return {
        "id": s.get("id"),
        "score": s.get("score"),
        "grade": s.get("grade"),
        "submitted_at": s.get("submitted_at"),
        "workflow_state": s.get("workflow_state"),
        "late": s.get("late"),
        "missing": s.get("missing"),
        "attempt": s.get("attempt"),
        "comments": comments,
        "rubric_assessment": rubric_assessment,
        "attachments": _extract_attachments(s),
    }


# ============================================================================
# MCP Tools - Aggregator
# ============================================================================


@mcp.tool()
async def get_full_course_context(course_id: int) -> dict:
    """
    Get EVERYTHING for a course in one call: details, syllabus, assignments,
    announcements, discussions, modules, files, and grades.

    Args:
        course_id: Canvas course ID

    Returns:
        {course, assignments, announcements, discussions, modules, files, grades}
    """
    results = await asyncio.gather(
        get_course(course_id),
        get_assignments(course_id),
        get_announcements(course_id),
        get_discussions(course_id),
        get_modules(course_id),
        get_files(course_id),
        get_quizzes(course_id),
        return_exceptions=True,
    )

    def safe(result, key: str):
        if isinstance(result, Exception):
            log.warning(f"Failed to fetch {key} for course {course_id}: {result}")
            return {key: [], "error": str(result)}
        return result

    return {
        "course": safe(results[0], "course"),
        "assignments": safe(results[1], "assignments"),
        "announcements": safe(results[2], "announcements"),
        "discussions": safe(results[3], "discussions"),
        "modules": safe(results[4], "modules"),
        "files": safe(results[5], "files"),
        "quizzes": safe(results[6], "quizzes"),
    }


# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    mcp.run()
