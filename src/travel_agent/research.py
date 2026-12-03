
"""Search the web and extract source-grounded tourist activities."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from travel_agent.schemas import (
    Activity,
    ActivityData,
    ActivityEnrichmentData,
    ActivityEnrichmentResult,
    ActivityExtraction,
)

logger = logging.getLogger(__name__)

load_dotenv()


MAX_IMAGE_SIZE = 8 * 1024 * 1024  # 8 MB

IMAGE_EXTENSIONS = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
}


class ResearchConfigurationError(RuntimeError):
    """Raised when required DeepSeek research settings are missing."""


def _deepseek_web_research(system_prompt: str, user_prompt: str) -> str:
    """Research using DeepSeek's server-side web search and URL-reading tools."""
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise ResearchConfigurationError("DEEPSEEK_API_KEY is required for web research.")

    response = requests.post(
        "https://api.deepseek.com/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": "deepseek-flash",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0,
            "thinking": {"type": "enabled"},
            "tools": [
                {"type": "deepseek_web_search"},
                {"type": "deepseek_read_url"},
            ],
        },
        timeout=(10, 120),
    )
    response.raise_for_status()
    payload = response.json()

    if not isinstance(payload, dict):
        raise TypeError("DeepSeek web research returned an invalid response.")
    if payload.get("error"):
        raise RuntimeError(f"DeepSeek web research failed: {payload['error']}")

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("DeepSeek web research returned no completion choices.")

    choice = choices[0]
    if choice.get("finish_reason") == "length":
        raise RuntimeError(
            "DeepSeek web research was truncated at the output limit; "
            "reduce the requested result count or increase the model output limit."
        )

    message = choice.get("message")
    if not isinstance(message, dict):
        raise TypeError("DeepSeek web research returned no assistant message.")

    search_performed = False
    server_tool_calls = message.get("server_tool_calls", [])
    if isinstance(server_tool_calls, list):
        for step in server_tool_calls:
            if not isinstance(step, dict):
                continue
            calls = step.get("calls", [])
            if not isinstance(calls, list):
                continue
            for call in calls:
                if not isinstance(call, dict) or call.get("type") != "deepseek_web_search":
                    continue
                action = call.get("action")
                if (
                    call.get("status") == "completed"
                    and isinstance(action, dict)
                    and action.get("type") == "search"
                ):
                    search_performed = True
                    break
            if search_performed:
                break

    if not search_performed:
        raise RuntimeError("DeepSeek did not return completed web search results.")

    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("DeepSeek web research returned no textual results.")

    citations_by_end: dict[int, list[str]] = {}
    annotations = message.get("annotations", [])
    if isinstance(annotations, list):
        for annotation in annotations:
            if not isinstance(annotation, dict) or annotation.get("type") != "url_citation":
                continue
            citation = annotation.get("url_citation")
            if not isinstance(citation, dict):
                continue
            url = citation.get("url")
            start_index = annotation.get("start_index")
            end_index = annotation.get("end_index")
            if (
                not isinstance(url, str)
                or not url.startswith(("https://", "http://"))
                or not isinstance(start_index, int)
                or not isinstance(end_index, int)
                or not 0 <= start_index <= end_index <= len(content)
            ):
                continue

            title = citation.get("title")
            label = title if isinstance(title, str) and title else url
            citation_note = f" [Source: {label} ({url})]"
            citations_by_end.setdefault(end_index, []).append(citation_note)

    for end_index in sorted(citations_by_end, reverse=True):
        notes = "".join(dict.fromkeys(citations_by_end[end_index]))
        content = content[:end_index] + notes + content[end_index:]

    return content


def _as_url_list(images: list[Any]) -> list[str]:
    """Extract unique HTTP image URLs from Tavily image results."""
    urls: list[str] = []

    for item in images:
        candidate = (
            item.get("url")
            if isinstance(item, dict)
            else item
        )

        if (
            isinstance(candidate, str)
            and candidate.startswith(("https://", "http://"))
        ):
            urls.append(candidate)

    return list(dict.fromkeys(urls))




def search_activity_images(
    extraction_model: TavilyClient,
    activity: str,
    destination: str,
) -> list[str]:
    """Find image candidates for one specific tourist activity."""

    response = extraction_model.invoke([
        SystemMessage(content=("""You are a travelling agent and need to find images to illustrate an itinerary.
        Find the most relevant images from which you can stract the image URL for downloading. 
        Rules:
        - Return only the direct image URL.
        - Do not return a webpage URL.
        - Do not return a Wikimedia Commons file page.
        - Prefer URLs ending in .jpg, .jpeg, .png, or .webp.
        - If no direct image URL is available, return NONE.
        - Do not invent or construct URLs.""")),
        HumanMessage(content=f"""for the touristic attraction {activity.name} in {destination}, described 
        as {activity.description}, find an imga URL"""),
    ])
    print("response.content.strip():", response.content.strip())
    url = response.content.strip()

    if (
        isinstance(url, str)
        and url.startswith(("https://", "http://"))
    ):
        url = url
    else:
        url=[]
    return url #_as_url_list(url)


def _get_image_cache_dir() -> Path:
    """Return the local directory used to cache downloaded images."""
    configured_path = os.getenv("TRAVEL_PLANNER_IMAGE_CACHE")

    if configured_path:
        cache_dir = Path(configured_path)
    else:
        project_root = Path(__file__).resolve().parents[2]
        cache_dir = project_root / ".cache" / "travel_planner" / "images"

    cache_dir.mkdir(parents=True, exist_ok=True)

    return cache_dir


def download_activity_image(
    image_url: str | None,
    activity_id: str,
) -> str | None:
    """Download an image and return its cached local file path."""

    if not image_url:
        return None

    parsed_url = urlparse(image_url)

    if (
        parsed_url.scheme not in {"http", "https"}
        or not parsed_url.netloc
    ):
        logger.warning("Invalid image URL: %s", image_url)
        return None

    cache_dir = _get_image_cache_dir()

    temporary_path: str | None = None

    try:
        with requests.get(
            image_url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=(5, 15),
            stream=True,
        ) as response:

            response.raise_for_status()

            content_type = (
                response.headers.get("Content-Type", "")
                .split(";")[0]
                .strip()
                .lower()
            )

            extension = IMAGE_EXTENSIONS.get(content_type)

            if not extension:
                logger.warning(
                    "Unsupported image content type '%s': %s",
                    content_type,
                    image_url,
                )
                return None

            content_length = response.headers.get("Content-Length")

            if content_length:
                try:
                    if int(content_length) > MAX_IMAGE_SIZE:
                        logger.warning(
                            "Image exceeds the maximum allowed size: %s",
                            image_url,
                        )
                        return None
                except ValueError:
                    pass

            final_path = cache_dir / f"{activity_id}{extension}"

            # Reuse an existing cached image.
            if final_path.exists() and final_path.stat().st_size > 0:
                return str(final_path)

            total_size = 0

            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=cache_dir,
                suffix=".tmp",
                delete=False,
            ) as temporary_file:

                temporary_path = temporary_file.name

                for chunk in response.iter_content(chunk_size=64 * 1024):
                    if not chunk:
                        continue

                    total_size += len(chunk)

                    if total_size > MAX_IMAGE_SIZE:
                        logger.warning(
                            "Image exceeds the maximum allowed size: %s",
                            image_url,
                        )
                        return None

                    temporary_file.write(chunk)

            if total_size == 0:
                logger.warning("Downloaded image is empty: %s", image_url)
                return None

            os.replace(temporary_path, final_path)
            temporary_path = None

            logger.info(
                "Downloaded image for activity %s",
                activity_id,
            )

            return str(final_path)

    except requests.RequestException as exc:
        logger.warning(
            "Could not download image (%s): %s",
            image_url,
            exc,
        )
        return None

    except OSError:
        logger.exception(
            "Could not save image for activity %s",
            activity_id,
        )
        return None

    finally:
        if temporary_path and os.path.exists(temporary_path):
            try:
                os.remove(temporary_path)
            except OSError:
                logger.warning(
                    "Could not remove temporary image file: %s",
                    temporary_path,
                )


def _enrich_activity_image(
    activity: Activity,
    extraction_model: TavilyClient,
    destination: str,
) -> Activity:
    """Find and download the first accessible image for an activity."""

    try:
        image_urls = search_activity_images(
            extraction_model=extraction_model,
            activity=activity,
            destination=destination,
        )

    except Exception:
        logger.exception(
            "Image search failed for activity: %s",
            activity.name,
        )
        return activity

    #for image_url in image_urls:
    image_path = download_activity_image(
        image_url=image_urls,
        activity_id=activity.id,
    )
    print(image_urls)
    print("image_path:",image_path)
    if image_path:
        return activity.model_copy(
            update={
                "image_url": image_url,
                "image_path": image_path,
            }
        )

    logger.warning(
        "No accessible image found for activity: %s",
        activity.name,
    )

    return activity


def enriched_activity(
    model: ChatOpenAI,
    destination: str,
    activities: list[ActivityData],
) -> list[ActivityData]:

    if not activities:
        return []

    activity_list = "\n".join(
        f"- ID: {activity.id} | Name: {activity.name}"
        for activity in activities
    )

    research_prompt = """
    You are an experienced travel researcher.

    Research ALL the activities provided.
    Use DeepSeek's web search and URL-reading tools to consult current sources.

    Instructions:
    - Use reliable sources whenever available.
    - Prefer official attraction websites.
    - Never invent missing information.
    - Distinguish estimated values from verified facts.
    - Ensure information refers to the exact attraction.
    - Keep information about each attraction separate.
    - Do not omit any requested activity.
    - For source_url, use a page dedicated to that exact attraction.
    - Do not use roundups, listicles, city guides, category pages, or homepages
      that discuss several attractions.
    - Never reuse one source_url for different activities.
    - If no attraction-specific source is found, use None.

    Investigate:
    - Location and address
    - Estimated duration
    - Estimated price per person and currency
    - Latitude and longitude
    - Opening hours for each weekday
    - Booking requirements
    - Source URL

    For prices:
    - Extract numeric values or ranges.
    - Use ISO 4217 currency codes.
    - Never assume a currency.

    For unavailable information, state None.
    Be conservative with estimated prices and durations.
    """

    research_text = _deepseek_web_research(
        research_prompt,
        f"""
        Destination: {destination}

        Research these activities individually:

        {activity_list}

        Clearly associate every finding with its activity ID.
        """,
    )

    logger.info(
        "Research text length: %d characters",
        len(research_text),
    )

    extraction_model = model.with_structured_output(
        ActivityEnrichmentResult,
        method="function_calling",
        include_raw=True,
    )

    batch_size = 2
    extracted_by_id: dict[str, ActivityEnrichmentData] = {}
    batches = [
        (start // batch_size + 1, activities[start:start + batch_size])
        for start in range(0, len(activities), batch_size)
    ]

    def extract_batch(
        batch_number: int,
        batch: list[ActivityData],
    ) -> tuple[int, set[str], dict[str, Any]]:
        batch_ids = {activity.id for activity in batch}

        batch_description = "\n".join(
            f"- ID: {activity.id} | Name: {activity.name}"
            for activity in batch
        )

        logger.info(
            "Extracting activity enrichment batch %d/%d.",
            batch_number,
            len(batches),
        )

        extraction_result = extraction_model.invoke([
            SystemMessage(content="""
                Extract enrichment information from the research.

                Return information ONLY for the activities explicitly
                listed in the user message.

                Rules:
                - Preserve the exact original activity IDs.
                - Do not create new activities.
                - Do not include name, description or category.
                - Do not mix information between attractions.
                - Use only information supported by the research.
                - Use null for unavailable optional fields.
                - source_url must be a page dedicated to that exact attraction.
                - Reject roundups, listicles, city guides, category pages, and
                  homepages covering multiple attractions.
                - Do not reuse a source_url for another activity; use null if
                  no attraction-specific page is cited.
                - Keep opening hours concise but include each weekday
                  when the information is available.
            """),
            HumanMessage(content=f"""
                Activities to extract:

                {batch_description}

                Research:

                {research_text}
            """),
        ])
        return batch_number, batch_ids, extraction_result

    with ThreadPoolExecutor(max_workers=min(4, len(batches))) as executor:
        batch_results = executor.map(
            lambda item: extract_batch(*item),
            batches,
        )

        for batch_number, batch_ids, extraction_result in batch_results:
            raw = extraction_result["raw"]
            parsed = extraction_result["parsed"]

            logger.info(
                "Batch extraction metadata: %s",
                raw.response_metadata,
            )

            if parsed is None:
                raise ValueError(
                    "Activity enrichment extraction failed for batch "
                    f"{batch_number}. "
                    f"Finish reason: "
                    f"{raw.response_metadata.get('finish_reason')}"
                )

            for extracted in parsed.activities:
                if extracted.id not in batch_ids:
                    logger.warning(
                        "Ignoring unexpected activity ID: %s",
                        extracted.id,
                    )
                    continue

                extracted_by_id[extracted.id] = extracted

    source_url_counts: dict[str, int] = {}
    for extracted in extracted_by_id.values():
        if extracted.source_url:
            source_url_counts[extracted.source_url] = (
                source_url_counts.get(extracted.source_url, 0) + 1
            )

    enriched_activities = []

    for original in activities:
        extracted = extracted_by_id.get(original.id)

        if extracted is None:
            enriched_activities.append(original.model_copy(update={"source_url": None}))
            continue

        enriched_data = extracted.model_dump(
            exclude_unset=True,
            exclude_none=True,
            exclude={"id"},
        )
        source_url = extracted.source_url
        if source_url and source_url_counts[source_url] > 1:
            logger.warning(
                "Ignoring a source URL reused for multiple activities: %s",
                source_url,
            )
            source_url = None
        enriched_data["source_url"] = source_url

        enriched_activities.append(
            ActivityData.model_validate({
                **original.model_dump(),
                **enriched_data,
            })
        )

    return enriched_activities


def split_text_into_batches(
    text: str,
    batch_size: int = 12_000,
    overlap: int = 4_500,
) -> list[str]:
    """Split research text into overlapping batches."""
    batches = []
    start = 0

    while start < len(text):
        end = min(start + batch_size, len(text))
        batches.append(text[start:end])

        if end == len(text):
            break

        start = end - overlap

    return batches


    
def search_activities(
    destination: str,
    preferences: dict,
    max_results: int = 50,
) -> list[Activity]:
    """Find activities, validate their sources, and enrich them with images."""

    destination = destination.strip()

    if not destination:
        raise ValueError("Please enter a destination city.")

   
    model = ChatOpenAI(
        base_url="https://api.deepseek.com",
        api_key=os.environ["DEEPSEEK_API_KEY"],
        model=os.getenv(
            "DEEPSEEK_MODEL",
            "deepseek-flash",
        ),
        temperature=0,
        max_retries=3,
        timeout=120,
        extra_body={
            "thinking": {
                "type": "disabled"
            }
        },
    )

  
    system_prompt = f"""
    You are a travel research assistant.

    Research real tourist and leisure activities in the specified destination.
    
    Give preference to search in webpages which give suggestions about several activities for a 
    chosen location, such as '10 thing to do in Paris'.

    If there are day trips commonly made by tourists from the chosen destination, also ass that. In this case, add notes
    about the distance from the destination and approximate travel time.
    
    Find distinct activities.

    For each activity, collect:
    - name
    - description
    - category
    - location
    - estimated_duration_hours
    - estimated_price
    - special_notes
    - source_url

    Do not include meal related activities, unless they are very turistic, such as food markets, famous chocolate rooms, and so on. 
    If this food related activity can replace a meal, suggested_item_type="meal", otherwise suggested_item_type="activity". 
    

    RESEARCH RULES:

    Use DeepSeek's web search and URL-reading tools before drafting the results.
    1. Use only information supported by reliable sources.
    2. For source_url, use a page dedicated to that exact attraction, not a roundup
       or city guide covering several activities. Use null if no such page is found.
    3. Copy source_url exactly from a consulted source.
    4. Never invent URLs, prices, opening hours, addresses, or facts.
    5. Use null when information is unavailable.
    6. Prefer distinct and interesting activities.
    7. Avoid generic suggestions such as walking around the city.
    8. Suggest one specific location per activity.
    9. Write short descriptions and concise special notes.

    USER PREFERENCES:

    Consider the supplied interests, travel pace, walking limitations,
    places to visit, things to avoid, accessibility requirements,
    additional notes, travel dates, and children.

    If travel dates are provided, prioritize seasonal activities and
    events occurring during that period.

    If no dates are provided, consider seasonal activities occurring
    during the next four weeks.

    For accessibility, walking limitations, and children, mention
    relevant restrictions or suitability in special_notes.

    CATEGORIES:

    Use consistent short categories:
    Sightseeing, Museums & Culture, Nature & Outdoors,
    Food & Drinks, Entertainment, Shopping, Local Experiences,
    or Seasonal Activities.

    - Aim for {max_results} distinct activities; this is a broad catalog, not a top-10 list.
    - Search across multiple themes: landmarks, museums, parks, beaches, markets, neighborhoods,
      viewpoints, cultural venues, tours, and day trips.
    - Do not stop after the first search result page or one popular-activities article.
    - Include only specific, distinct, source-supported activities. If fewer than {max_results}
      can be verified, return all verified results rather than inventing or padding.
    """

    
    print("destination")
    print(destination)
    print("json.dumps(preferences, indent=2, ensure_ascii=False)")
    print(json.dumps(preferences, indent=2, ensure_ascii=False))

    research_text = _deepseek_web_research(
        system_prompt,
        f"""Research activities in: {destination}

Preferences and personal travel information:
{json.dumps(preferences, indent=2, ensure_ascii=False)}""",
    )
    logger.info("Extracted research_text length: %s", len(research_text))
    logger.info("Extracted research_text preview: %r", research_text[:3000])

    research_batches = split_text_into_batches(research_text)

    
    extraction_model = model.with_structured_output(
        ActivityExtraction,
        method="function_calling",
        include_raw=True,
    )

   
    extracted_activities: list[Activity] = []
    existing_activities: list[dict] = []



    for batch_number, batch in enumerate(research_batches, start=1):

        logger.info(
            "Extracting activities from research batch %d/%d (%d characters)",
            batch_number,
            len(research_batches),
            len(batch),
        )

        extraction_result = extraction_model.invoke([
            SystemMessage(content="""
                You are a data extraction assistant.

                Extract tourist activities from the provided research.
                Follow the ActivityExtraction schema strictly.

                Never invent missing information.
                Use only information supported by the research.
                Use None for unavailable optional fields.

                Keep descriptions and special notes concise.
                Do not include duplicate activities.
            """),
            HumanMessage(content=f"""
                Extract the activities from this research batch.

                Research:
                {batch}

                Already extracted activities:
                {json.dumps(existing_activities, ensure_ascii=False)}

                Do not extract activities that are already present.
                Avoid duplicates with different names that refer to the same
                place or experience.
            """),
        ])

        parsed = extraction_result["parsed"]

        if parsed is None:
            raw = extraction_result["raw"]
            raise ValueError(
                f"Activity extraction failed at batch {batch_number}. "
                f"Finish reason: {raw.response_metadata.get('finish_reason')}. "
                f"Invalid tool calls: {raw.invalid_tool_calls}"
            )

        extracted_activities.extend(parsed.activities)

        existing_activities = [
            activity.model_dump(mode="json")
            for activity in extracted_activities
        ]

    logger.info(
        "Extracted %d activities from %d research batches",
        len(extracted_activities),
        len(research_batches),
    )

    activities = ActivityExtraction(activities=extracted_activities)

    # Step 4: Search and download images individually.
    enriched_activities: list[Activity] = []

    print("activities.activities 0: ")
    print(activities.activities)
    activities.activities = enriched_activity(model, destination, activities.activities)
    '''for index, activity in enumerate(activities.activities):

        activity_aux = enriched_activity(model, destination, activity)
        activities.activities[index] = activity_aux'''

    '''url_extraction_model = research_model
    
    for index, activity in enumerate(activities.activities, start=1):
        logger.info(
            "Searching image %d/%d: %s",
            index,
            len(activities.activities),
            activity.name,
        )

        enriched_activity = _enrich_activity_image(
            activity=activity,
            extraction_model=url_extraction_model,
            destination=destination,
        )

        print(enriched_activity)
        enriched_activities.append(enriched_activity)'''

    print("activities.activities")
    print(activities.activities)
    return activities.activities #enriched_activities



