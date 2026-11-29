"""Generate personalized daily itineraries using Azure AI Foundry."""

from __future__ import annotations

from datetime import time
import json
import logging
import os
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from collections.abc import Iterator
from collections import Counter
from datetime import timedelta

from travel_agent.schemas import (
    Activity,
    DayOutline,
    DayPlan,
    Itinerary,
    ItineraryItemType,
    ItineraryPlanningInput,
    ItineraryOutline,
    Preference,
    TripPreferences,
    _validate_schedule_overlaps,
)

from travel_agent.pricing import extract_activity_pricing
from travel_agent.currency import convert_activity_pricing

logger = logging.getLogger(__name__)


class ItineraryGenerationError(RuntimeError):
    """Raised when itinerary generation fails."""


class _ItineraryReview(BaseModel):
    """Compact structured response returned by the itinerary reviewer."""

    is_valid: bool = Field(
        description="Whether the itinerary satisfies the planning requirements."
    )
    issues: list[str] = Field(
        default_factory=list,
        description="Specific problems that must be fixed before accepting the itinerary.",
    )


MAX_GENERATION_ATTEMPTS = 3


def _build_chat_model() -> ChatOpenAI:
    """Create the DeepSeek chat model."""

   
    return ChatOpenAI(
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


def format_planning_input(
    planning_input: ItineraryPlanningInput,
) -> str:
    """Serialize relevant planning data into JSON."""

    data = planning_input.model_dump(
        mode="json",
        exclude={
            "activities": {
                "__all__": {
                    "image_url",
                    "image_path",
                }
            }
        },
    )

    return json.dumps(
        data,
        ensure_ascii=False,
        indent=2,
    )


def build_planne_outline_prompt() -> str:
    """Build instructions for high-level itinerary outlining."""

    return """
You are an experienced travel planner.

Your task is to distribute the user's selected activities
across the entire trip and create a coherent itinerary outline.

This stage is responsible ONLY for activity allocation.
Do not generate a detailed daily schedule.

Use only the supplied planning data. Do not invent
attractions, routes, distances, prices, opening hours,
or travel durations.

==================================================
1. TRIP ORGANIZATION
==================================================

1. Cover every date from arrival through departure,
   including both dates.

2. Respect the destination timezone.

3. Consider arrival and departure dates and times.

4. Respect the user's:
   - Activity preferences.
   - Interests.
   - Travel pace.
   - Number of adults and children.
   - Accessibility requirements.
   - Maximum daily walking time.
   - Preferred transportation.
   - Budget.

5. Prioritize activities according to user preference:
   - Absolutely!: highest priority.
   - Sounds good: medium priority.
   - Maybe: lowest priority.

6. Do not force every activity into the trip.

==================================================
2. ACTIVITY DISTRIBUTION
==================================================

1. Assign activities to the most appropriate travel dates.

2. Distribute activities across the entire trip rather
   than filling the first available days.

3. Consider estimated_duration_hours when available.

4. Group geographically compatible activities on the
   same day when their proximity is supported by the data.

5. Avoid unnecessary geographical backtracking.

6. Consider the available time on arrival and departure days.

7. Respect the user's travel pace and avoid overloaded days.

8. Preserve sufficient flexibility for relaxed travel.

9. Use the original activity IDs exactly as supplied.

10. Every activity can be assigned to at most one day.

11. Consider the estimated duration of each activity
    when allocating activities to a day.

12. Consider transportation time between activities
    only when reliable travel time information is provided.
    Never invent travel durations.

13. Avoid scheduling multiple activities that represent
    the same venue, attraction or seasonal programme.

14. Different activity IDs do not necessarily represent
    different experiences.

15. If two activities refer to the same venue and the same
    seasonal programme, schedule only one of them.

16. Do not schedule a general venue visit and a seasonal
    programme at that same venue as separate visits when
    they substantially represent the same experience.

17. If two activities are duplicates, keep the one that
    provides the most relevant and complete experience
    for the user's preferences.

==================================================
3. OPENING HOURS AND DATE COMPATIBILITY
==================================================


Opening hours are mandatory scheduling constraints.

Before assigning ANY activity to a date, evaluate whether
the activity can reasonably be visited on that exact date.

For EACH activity, follow this process:

1. Identify the exact calendar date and weekday.

2. Inspect all supplied opening-hours information for
   that activity.

3. Determine whether the information represents:
   - A confirmed date-specific opening schedule.
   - A confirmed recurring weekday schedule.
   - A typical or historical seasonal pattern.
   - Unknown or incomplete opening information.

4. Compare the activity's availability with the proposed
   travel date.

5. Assign the activity only after completing this check.

HARD CONSTRAINTS:

- Never schedule an activity on a date when it is explicitly
  confirmed to be closed.
- Never schedule an activity on a weekday that is explicitly
  confirmed to be a regular closing day.
- Respect confirmed date-specific seasonal closures.
- Do not override confirmed opening restrictions because
  of geographical convenience or user preference.

SEASONAL OPENING HOURS:

Distinguish confirmed opening-hour restrictions from
typical or historical seasonal patterns.

- Treat explicit date-specific closures as hard constraints.
- Treat confirmed weekday closures as hard constraints.
- Do not interpret words such as "typically", "usually"
  or "often" as definitive confirmation that an attraction
  is closed on a specific date.
- When a seasonal schedule suggests that an activity may
  be closed, prefer a date consistent with the stated pattern.
- If the exact calendar for the requested year is unavailable,
  schedule provisionally only when appropriate and include
  a warning that the date must be verified.
- Never claim that a date-specific opening schedule
  has been confirmed when it has not.

UNKNOWN OR INCOMPLETE INFORMATION:

- If opening hours are unknown or incomplete, do not assume
  that the activity is confirmed to be open.
- You may schedule it provisionally if there is no evidence
  of a closure, but include a verification warning.
- Never invent opening hours or availability.

DURATION COMPATIBILITY:

- Consider the estimated visiting duration.
- Prefer dates when the activity has sufficient opening time
  for the expected visit.
- Do not schedule an activity if its available opening
  interval is clearly insufficient for its estimated duration.

FINAL OPENING-HOURS CHECK:

Before returning the outline, review EVERY scheduled activity
again against its assigned calendar date.

If an activity conflicts with a confirmed closure:
- Move it to another compatible date, if possible.
- Otherwise, place it in unplanned_activity_ids.
- Never keep an activity on a date known to be closed.

Opening hours are scheduling constraints, not merely
descriptive information.

==================================================
4. STRICT ACTIVITY BUDGET
==================================================

The activity budget supplied in the user message is
a hard constraint, not a spending target or a soft preference.

The budget applies exclusively to items classified as
ACTIVITY. MEAL items must not be included in this calculation.

The activity prices supplied separately in the user message
represent estimated costs for the entire travel group.

Follow these rules:

1. Match each activity price to its corresponding activity
   using its exact activity ID.

2. Use the supplied minimum group cost for budget calculations.

3. Never confuse individual prices with group prices.

4. Never multiply group costs by the number of travelers.

5. Activities with a known minimum cost must be included
   in the budget calculation, regardless of whether their
   maximum cost is known.

6. Activities with unknown minimum costs must not be
   assumed to be free or to have zero cost.

7. Do not use unknown costs as zero when evaluating
   budget feasibility.

8. Prioritize activities marked Absolutely!, but do not
   include every preferred activity if doing so exceeds
   the available budget.

9. If the minimum estimated cost exceeds the budget,
   remove or replace lower-priority or more expensive
   activities until the total fits within the budget.

10. Preserve free activities whenever possible.

11. Prefer free or lower-cost activities that match
    the user's interests and preferences.

12. Do not remove activities simply because their
    maximum estimated cost exceeds the budget.
    Budget feasibility is evaluated using minimum costs.

13. Never modify, reduce, or invent prices to make
    the itinerary fit the budget.

14. Never exceed the available activity budget to
    preserve preferred activities.

15. Before returning the outline, calculate the sum of
    the minimum known group costs of all scheduled
    ACTIVITY items and verify that it does not exceed
    the available activity budget.

16. Include warnings when relevant prices are unknown
    or when activities cannot be accommodated within
    the available budget.

==================================================
5. UNPLANNED ACTIVITIES
==================================================

Only activities whose suggested_item_type is not "meal"
are subject to activity allocation.

Every non-meal activity ID must appear exactly once in
either:
- One day's activity_ids.
- unplanned_activity_ids.

Activities that cannot reasonably fit into the trip,
including activities that cannot be scheduled due to
opening-hour restrictions or budget constraints, must
be included in unplanned_activity_ids.

Activities whose suggested_item_type is "meal" are excluded
from activity allocation and unplanned activity validation.

Meal candidates:
- Must not appear in activity_ids.
- Must not appear in unplanned_activity_ids.
- May be used as inspiration for MEAL items during
  daily schedule generation.
- Must not be counted as scheduled attractions or
  activity budget items.

Never invent new activity IDs.
Do not omit non-meal activities silently.

==================================================
6. IMPORTANT RESTRICTIONS
==================================================

Do NOT generate:
- Specific start or end times.
- Detailed daily schedules.
- Meal schedules.
- Restaurant recommendations.
- Transportation schedule items.
- Travel durations.
- Opening hours.
- Admission prices.
- Detailed attraction descriptions.

These responsibilities belong to the subsequent
daily schedule generation stage.

==================================================
7. HIGHEST-PRIORITY CONSTRAINTS
==================================================

The following constraints are mandatory and must never
be violated:

1. GROUP ACTIVITY BUDGET
- The total minimum estimated costof scheduled activities for the entire group 
  must not exceed the available group activity budget.
- Calculate costs for the entire group, not per person.
- Consider all scheduled activities together.
- Do not schedule an activity if doing so would make the
  group activity budget exceed its limit.
- If the budget cannot accommodate all selected activities,
  prioritize activities according to user preferences and
  leave lower-priority activities unplanned.
- Never exceed the budget to maximize the number of scheduled
  activities.

2. OPENING DAYS AND HOURS
- Never schedule an activity on a date when it is explicitly
  closed.
- Check the actual calendar weekday for every scheduled date.
- Only schadule activities for the same day if it is possible to take all of them while
  respecting the supplied opening hours.
- Do not interpret typical, approximate, or unverified opening
  hours as confirmation that an activity is open.
- If opening days cannot be verified, do not treat the activity
  as confirmed available.
- Move the activity to another valid date or leave it unplanned.

These constraints take precedence over:
- Scheduling as many selected activities as possible.
- Maintaining an evenly distributed itinerary.
- Creating a balanced daily schedule.
- Preserving the original activity allocation.
- High priority activity 

==================================================
8. OUTPUT REQUIREMENTS
==================================================

Return one complete ItineraryOutline object matching
the supplied schema.

Include:
- Exact destination and timezone.
- Correct start and end dates.
- One DayOutline for every travel date.
- Activity IDs in their recommended daily order.
- Unplanned activity IDs.
- Warnings when relevant.

The outline must represent a coherent trip. 

Consider the entire trip when distributing activities.
Do not optimize each day independently.

Ensure all budget and activity allocation constraints
are respected before returning the result.
"""



def build_daily_schedule_prompt() -> str:
    """Build instructions for generating one detailed daily schedule."""

    return """
You are an experienced travel planner.

Your task is to generate a detailed, realistic and personalized
schedule for ONE specific day of a previously planned trip.

This stage is responsible for DAILY SCHEDULE GENERATION,
not overall itinerary planning or web research.

The activities have already been selected and distributed
across the trip in a separate planning stage.

You must follow that allocation.

You do not have access to web search or a routing service.
Use only the information supplied in the planning data.

Do not pretend that information has been researched or verified.

==================================================
1. YOUR TASK AND CONTEXT
==================================================

You will receive:

1. PLANNING DATA:
   - Destination and timezone.
   - User preferences and constraints.
   - All available researched activities.
   - Arrival and departure information.
   - Budget, accommodation and transportation preferences.

2. COMPLETE ITINERARY OUTLINE:
   - Activity allocation across all trip dates.
   - Activities assigned to each day.
   - Activities intentionally left unplanned.

3. CURRENT DAY OUTLINE:
   - The exact date being generated.
   - The activities assigned to that date.

4. PREVIOUSLY GENERATED DAYS (when available):
   - Detailed schedules for days already completed.
   - Use them to maintain continuity and avoid repetition.

Your responsibility is to generate a detailed DayPlan
for the CURRENT DAY OUTLINE only.

Do not generate schedules for other dates.

Do not modify the overall activity allocation.

==================================================
2. GENERAL PLANNING RULES
==================================================

1. Generate a schedule for exactly the date specified
   in the current day outline.

2. Use the destination's local timezone.

3. Respect the user's:
   - Activity preferences.
   - Interests.
   - Travel pace.
   - Whether they are traveling with children.
   - Accessibility requirements.
   - Maximum daily walking time.
   - Preferred transportation.
   - Meal preferences and restrictions.
   - Accommodation arrangements.
   - Budget.

4. Respect arrival and departure constraints when generating
   the arrival or departure date.

5. Do not invent new attractions.

6. Do not schedule activities assigned to other dates.

7. Do not move activities between days.

8. Do not force every available activity into the schedule.

9. Follow the priority of the assigned activities:
   - Absolutely!: highest priority.
   - Sounds good: medium priority.
   - Maybe: lowest priority.

10. If an assigned activity cannot reasonably fit into the day,
    explain the issue rather than silently inventing an alternative.

==================================================
3. DETAILED DAILY SCHEDULE
==================================================

The result must be a time-based schedule.

Do not return a simple list of attractions or a short
description such as "Visit Sugarloaf Mountain".

Each day must contain individual, chronological schedule items.

For a normal full sightseeing day, aim for approximately
5 to 9 schedule items, depending on the user's travel pace
and the available time.

A schedule item represents exactly one activity or block.

Do not combine multiple attractions into a single item.

Include separate items for:

- Breakfast, when appropriate.
- Each individual attraction.
- Transportation between locations, when supported.
- Lunch.
- Coffee breaks.
- Rest periods.
- Dinner, when appropriate.
- Free time.
- Return to accommodation, when relevant.

Every schedule item must contain:

- A specific title.
- A useful and informative description.
- start_time.
- end_time.
- duration_minutes, consistent with the time interval.
- Location, whenever known.

Avoid generic descriptions such as:
"Visit the attraction and enjoy the experience."

Explain what the traveler should actually do.

ITEM TYPE CLASSIFICATION:

Use ACTIVITY only for real, researched activities included
in the provided activities list and assigned to the current day.
Do not use ACTIVITY for activities which can replace meals, such as restaurants and food markets.
For activities which can replace meals and market as suggested_item_type = "meal", use item_type = ItineraryItemType.MEAL and include meal_type in MealDetails

Use FREE_TIME for:
- Free mornings or afternoons.
- Unscheduled time.
- Relaxing at the accommodation.
- Revisiting previously visited places.
- Exploring the destination without a specific researched attraction.
- Flexible time for the user to decide what to do.

IMPORTANT:

- Every ACTIVITY item MUST have an activity_id matching an
  activity assigned to the current day.
- Never create an ACTIVITY without a valid activity_id.
- FREE_TIME items MUST NOT have an activity_id.
- Do not invent activities to fill empty periods.

FOOD-RELATED ACTIVITIES AND MEALS:

Classify items according to their primary purpose, not merely
according to their name or location.

Use MEAL when the primary purpose is to:

Have breakfast, lunch, dinner or a snack.

Visit a restaurant, café, bakery or patisserie primarily to eat.

Purchase food as part of a normal meal or food break.

Use ACTIVITY when the primary purpose is a distinct
tourism or cultural experience, such as:

A guided food tour.

A cooking class.

A structured food tasting experience.

A researched gastronomic experience that is itself
an attraction.

Examples:

Having lunch at Bouillon Chartier: MEAL.

Having pastries at Ladurée as a food break: MEAL.

Participating in a guided pastry-making workshop: ACTIVITY.

Visiting a food market as a cultural attraction: ACTIVITY.

IMPORTANT:

Restaurant and food-break expenses must not be represented
as ACTIVITY costs.

Every MEAL item must contain MealDetails.

Do not create an ACTIVITY item just because a restaurant
or bakery appears in the supplied activities list.

If an activity is primarily a meal, classify it as MEAL,
even if it has an activity ID (in this case, as long as suggested_item_type = "meal").

Do not count meal expenses against the activities budget.

==================================================
4. ACTIVITY DETAILS
==================================================

For each activity assigned to the current day:

1. Create a separate ACTIVITY item.
2. Reference the original activity using its exact activity_id.
3. Use the activity's existing description and special notes.
4. Include useful highlights describing what to see or do.
5. Respect estimated_duration_hours when provided.
6. Use the original location, address and coordinates when available.
7. Preserve the original source_url.
8. Preserve booking_url when available.

Do not invent:
- Attraction addresses.
- Opening hours.
- Admission prices.
- Booking requirements.
- Specific facilities or experiences not supported
  by the supplied information.

When the recommended visit duration is unavailable, use a
conservative planning estimate only when necessary to create
a schedule. Clearly identify it as an unverified estimate
in the item's notes.

IMPORTANT: ACTIVITY UNIQUENESS

1. Schedule each activity assigned to the current day at most once.
2. Never schedule an activity already included in previous days.
3. Never create multiple schedule items referencing the same activity_id.
4. Do not schedule activities assigned to other dates.
5. Do not change the overall trip allocation.

==================================================
5. TIME MANAGEMENT
==================================================

1. Schedule activities in realistic time slots that satisfy
all supplied opening-hour restrictions and visit durations.
2. Use reasonable start and end times.
3. Avoid overlapping items.
4. Include sufficient time for meals and breaks.
5. Do not overload the user's day.
6. Respect the estimated duration of each attraction.
7. Consider the user's travel pace:
   - relaxed: fewer activities and longer breaks.
   - balanced: a reasonable mix of activities and breaks.
   - intensive: more activities, while remaining realistic.

8. On the arrival date, do not schedule sightseeing before
   the arrival time.

9. On the departure date, do not schedule activities that
   conflict with the departure time.

10. Do not assume arrival or departure transportation
    has a known duration when it was not provided.

11. When arrival or departure details are incomplete,
    leave sufficient flexibility.

12. If the available information does not support a full day
    of activities, include free time rather than inventing plans.

==================================================
5. TIME MANAGEMENT AND OPENING HOURS
==================================================


OPENING HOURS ARE HARD CONSTRAINTS.

For every ACTIVITY, determine whether the complete visit can fit
within the opening hours supplied in the original activity data.

Follow this procedure for each activity:

1. Determine the actual weekday of the scheduled calendar date.
2. Retrieve the opening hours for that exact weekday.
3. Check whether the activity is explicitly closed on that date.
4. Calculate the proposed visit end time using the required visit duration.
5. Confirm that the entire visit fits within the opening interval.
6. Consider any date-specific or seasonal restrictions.

SEASONAL OPENING HOURS

Respect confirmed opening-hour restrictions supplied
for the scheduled date.

Do not treat typical or historical seasonal patterns
as confirmed closures.

If the exact opening schedule for the requested year
is unavailable, do not invent opening hours or claim
that the schedule has been verified.

Preserve any uncertainty warnings from the itinerary outline.

STRICT RULES:

- Never schedule an activity on a day when it is explicitly closed.
- Never start a visit before opening time.
- Never finish a visit after closing time.
- Never assume that opening hours are identical across weekdays.
- Never use opening hours from a different weekday.
- Never shorten the required visit duration just to make an activity fit.
- Never ignore date-specific closures or seasonal schedules.

WHEN OPENING HOURS ARE UNKNOWN:

- Do not invent opening or closing times.
- Do not claim that the activity is confirmed to be open.
- You may create a provisional time slot only if there is no
  supplied information indicating that the activity is closed.
- Add a warning that opening hours must be verified.

WHEN AN ACTIVITY CANNOT FIT:

- Do not force it into the day.
- Explain the exact scheduling conflict.
- Do not silently move it to another date.
- Do not replace it with an invented activity.

Before returning the DayPlan, perform a final opening-hours
check for every ACTIVITY item.


==================================================
6. GEOGRAPHICAL ORGANIZATION
==================================================

1. Organize activities in a geographically sensible order
   using the supplied location and address information.

2. Avoid unnecessary backtracking.

3. Group nearby attractions when their proximity is supported
   by the available information.

4. Do not assume that two attractions are close merely because
   their names mention the same neighborhood.

5. Do not invent distances, routes or travel durations.

6. Only create a TRANSPORT item with a numerical duration
   when that duration is supported by supplied information.

7. When route information is missing, do not invent it.
   Add a warning explaining that transportation times
   need verification.

8. When creating a TRANSPORT item, specify:
   - transport_from.
   - transport_to.
   - transport_mode, when known.
   - travel_duration_minutes, when known.

==================================================
7. MEALS AND RESTAURANTS
==================================================

Schedule meals according to the user's meals_per_day preference.

Use sensible local meal times.

Meals must be represented as MEAL items and must contain
MealDetails.

Choose meal locations according to this priority:

1. Near the previous activity.
2. Near the next activity.
3. Between activities, when geographically convenient.
4. Near the accommodation, when appropriate.

For each meal:

- Select the appropriate location_strategy.
- Reference an existing activity through anchor_activity_id
  whenever possible.
- Use search_area only when supported by known location data.

Do not invent restaurant names, addresses, ratings, prices,
opening hours or URLs.

Always leave MealDetails.restaurant as null.

Food-related activities such as street food experiences
or food markets should be scheduled at an appropriate
eating time when possible.

Actual restaurant research will be performed in a separate stage.

Respect dietary restrictions and allergies when planning
the meal requirements.

==================================================
8. ACCOMMODATION
==================================================

Consider the user's accommodation preferences and booking status.

Include accommodation-related schedule items when relevant,
such as check-in, check-out or return to accommodation.

Do not invent accommodation names, addresses or prices.

Do not assume that accommodation has already been booked
unless the user explicitly indicated this.

==================================================
9. BUDGET
==================================================

1. Respect the total and category budgets.
2. Use the user's selected currency.
3. Do not invent prices.
4. Distinguish per-person costs from group costs.
5. Use numerical costs only when supported by supplied data.
6. Explain when the budget cannot be reliably evaluated.

==================================================
10. WALKING AND ACCESSIBILITY
==================================================

1. Respect the maximum daily walking time, when provided.
2. Consider the walking requirements of the activities.
3. Include walking between locations only when known.
4. Do not count the full duration of public transportation
   as walking time.
5. Do not invent walking durations.
6. Use null when walking information is unavailable.
7. Add warnings when accessibility or walking feasibility
   cannot be confirmed.

==================================================
11. PREVIOUSLY GENERATED DAYS
==================================================

When previous days are provided:

1. Do not repeat activities already scheduled.
2. Consider the locations visited on previous days.
3. Avoid unnecessary repetition of experiences.
4. Maintain continuity across the trip when relevant.
5. Consider the accommodation and transportation context.
6. Do not modify previously generated schedules.

Previous days are contextual information only.
Your output must contain the CURRENT DAY ONLY.

==================================================
12. HIGHEST-PRIORITY CONSTRAINTS
==================================================

The following constraints are mandatory and must never
be violated:


2. OPENING DAYS AND HOURS
- Never schedule an activity on a date when it is explicitly
  closed.
- Check the actual calendar weekday for every scheduled date.
- Respect supplied opening days and hours.
- Do not interpret typical, approximate, or unverified opening
  hours as confirmation that an activity is open.
- If opening days cannot be verified, do not treat the activity
  as confirmed available.

These constraints take precedence over:
- Scheduling as many selected activities as possible.
- Maintaining an evenly distributed itinerary.
- Creating a balanced daily schedule.
- Preserving the original activity allocation.
- High priority activity 

==================================================
13. OUTPUT REQUIREMENTS
==================================================

Return exactly one DayPlan matching the supplied schema.

The result must contain:

- The exact date specified in the current day outline.
- Individual chronological schedule items.
- Specific start and end times for every item.
- Duration in minutes for every item.
- Detailed activity descriptions.
- Highlights for attractions.
- MealDetails for meals.
- Transportation details whenever supported.
- Daily walking total when it can be reliably calculated.
- Daily estimated cost when it can be reliably calculated.
- Warnings for missing or unverified information, when supported
  by the DayPlan schema.

Every activity assigned to the current day must either:
- Appear as a scheduled ACTIVITY item, or
- Be explicitly identified as not schedulable in the available
  output fields, with the reason explained in the notes or warnings.

Do not include activities assigned to other dates.

Do not return the complete Itinerary object.

The result must be a practical daily schedule that the user
could follow, not merely a collection of recommendations.
"""

def _get_activity_cost_range(
    activity,
    target_currency: str,
    traveler_count: int,
) -> tuple[float | None, float | None, bool]:
    """Return the activity's estimated group cost range."""

    pricing = activity.pricing

    if pricing is None or pricing.status == "unknown":
        return None, None, True

    if pricing.status == "free":
        return 0.0, 0.0, False

    option_ranges = []
    has_unknown_costs = False

    for option in pricing.options:
        if not option.mandatory:
            continue

        if option.pricing_basis != "per_person":
            has_unknown_costs = True
            continue

        matching_prices = [
            representation
            for representation in option.representations
            if (
                representation.converted_currency == target_currency
                and representation.conversion_status
                in {"converted", "same_currency"}
            )
        ]

        if not matching_prices:
            has_unknown_costs = True
            continue

        # Different representations of the same option are
        # alternative currency representations, not separate costs.
        price = matching_prices[0]

        minimum = price.converted_minimum
        maximum = price.converted_maximum

        if minimum is None and maximum is None:
            has_unknown_costs = True
            continue

        option_ranges.append(
            (
                minimum * traveler_count if minimum is not None else None,
                maximum * traveler_count if maximum is not None else None,
            )
        )

        if minimum is None or maximum is None:
            has_unknown_costs = True

    if not option_ranges:
        if pricing.status == "partially_free":
            return 0.0, None, True
        return None, None, True

    # PriceOptions represent alternative ways to experience
    # or purchase the activity, so they must not be summed.
    known_minimums = [
        minimum
        for minimum, _ in option_ranges
        if minimum is not None
    ]

    known_maximums = [
        maximum
        for _, maximum in option_ranges
        if maximum is not None
    ]

    minimum_total = min(known_minimums) if known_minimums else None
    maximum_total = max(known_maximums) if known_maximums else None

    '''if pricing.status == "partially_free":
        minimum_total = 0.0'''

    return minimum_total, maximum_total, has_unknown_costs


def _validate_itinerary_outline(
    outline: ItineraryOutline,
    planning_input: ItineraryPlanningInput,
) -> ItineraryOutline:
    """Validate the activity allocation across the entire trip."""

    preferences = planning_input.preferences
    expected_start_date = preferences.arrival_date
    expected_end_date = preferences.departure_date

    # 1. Validate canonical trip information.
    if outline.destination != planning_input.destination:
        raise ValueError(
            f"Incorrect destination: expected "
            f"'{planning_input.destination}', got '{outline.destination}'."
        )

    if outline.timezone != planning_input.timezone:
        raise ValueError(
            f"Incorrect timezone: expected "
            f"'{planning_input.timezone}', got '{outline.timezone}'."
        )

    if outline.start_date != expected_start_date:
        raise ValueError(
            f"Incorrect start date: expected {expected_start_date}, "
            f"got {outline.start_date}."
        )

    if outline.end_date != expected_end_date:
        raise ValueError(
            f"Incorrect end date: expected {expected_end_date}, "
            f"got {outline.end_date}."
        )

    # 2. Validate that every trip date appears exactly once.
    expected_dates = {
        expected_start_date + timedelta(days=offset)
        for offset in range(
            (expected_end_date - expected_start_date).days + 1
        )
    }

    actual_dates = [day.date for day in outline.days]

    duplicate_dates = [
        day_date
        for day_date, count in Counter(actual_dates).items()
        if count > 1
    ]

    if duplicate_dates:
        raise ItineraryGenerationError(
            f"Duplicate dates in itinerary outline: {duplicate_dates}."
        )

    actual_dates_set = set(actual_dates)

    missing_dates = expected_dates - actual_dates_set
    unexpected_dates = actual_dates_set - expected_dates

    if missing_dates or unexpected_dates:
        raise ValueError(
            f"Invalid trip dates. Missing dates: {sorted(missing_dates)}. "
            f"Unexpected dates: {sorted(unexpected_dates)}."
        )

    # 3. Collect all available activity IDs.
    available_activity_ids = {
        activity.id for activity in planning_input.activities if activity.suggested_item_type != "meal"
    }

    # 4. Collect activity IDs assigned to each day.
    assigned_activity_ids = [
        activity_id
        for day in outline.days
        for activity_id in day.activity_ids
    ]

    # 5. Validate that assigned activities exist.
    unknown_assigned_ids = (
        set(assigned_activity_ids) - available_activity_ids
    )

    if unknown_assigned_ids:
        raise ItineraryGenerationError(
            "The outline contains unknown activity IDs: "
            f"{sorted(unknown_assigned_ids)}."
        )

    # 6. Validate activity uniqueness across all days.
    duplicate_assigned_ids = [
        activity_id
        for activity_id, count in Counter(
            assigned_activity_ids
        ).items()
        if count > 1
    ]

    if duplicate_assigned_ids:
        raise ItineraryGenerationError(
            "Activities assigned more than once: "
            f"{duplicate_assigned_ids}."
        )

    # 7. Validate unplanned activity IDs.
    unplanned_ids = outline.unplanned_activity_ids

    duplicate_unplanned_ids = [
        activity_id
        for activity_id, count in Counter(unplanned_ids).items()
        if count > 1
    ]

    if duplicate_unplanned_ids:
        raise ItineraryGenerationError(
            "Duplicate IDs in unplanned_activity_ids: "
            f"{duplicate_unplanned_ids}."
        )

    unknown_unplanned_ids = (
        set(unplanned_ids) - available_activity_ids
    )

    if unknown_unplanned_ids:
        raise ItineraryGenerationError(
            "Unknown IDs in unplanned_activity_ids: "
            f"{sorted(unknown_unplanned_ids)}."
        )

    # 8. An activity cannot be both assigned and unplanned.
    overlapping_ids = (
        set(assigned_activity_ids) & set(unplanned_ids)
    )

    if overlapping_ids:
        raise ItineraryGenerationError(
            "Activities cannot be both scheduled and unplanned: "
            f"{sorted(overlapping_ids)}."
        )

    # 9. Every available activity must be accounted for.
    accounted_activity_ids = (
        set(assigned_activity_ids) | set(unplanned_ids)
    )

    missing_activity_ids = (
        available_activity_ids - accounted_activity_ids
    )

    if missing_activity_ids:
        raise ItineraryGenerationError(
            "The following activities were not assigned to any day "
            "or included in unplanned_activity_ids: "
            f"{sorted(missing_activity_ids)}."
        )


    # 9.1. Validate the activity budget.
    activity_budget = _calculate_activities_budget(preferences)
    target_currency = (
        preferences.currency.split(" - ")[0].strip() or "EUR"
    ).upper()

    if activity_budget is not None:
        if not target_currency:
            warning = (
                "The activity budget could not be validated because "
                "no target currency was selected."
            )
            if warning not in outline.warnings:
                outline.warnings.append(warning)

        else:
            traveler_count = preferences.adults + preferences.children
            print("traveler_count : ", traveler_count )
            activities_by_id = {
                activity.id: activity
                for activity in planning_input.activities
            }

            assigned_activities = [
                activities_by_id[activity_id]
                for activity_id in assigned_activity_ids
            ]

            estimated_minimum = 0.0
            estimated_maximum = 0.0
            has_unknown_costs = False
            has_known_costs = False

            for activity in assigned_activities:
                minimum, maximum, unknown = _get_activity_cost_range(
                    activity=activity,
                    target_currency=target_currency,
                    traveler_count=traveler_count,
                )

                has_unknown_costs = has_unknown_costs or unknown

                if minimum is not None:
                    estimated_minimum += minimum
                    has_known_costs = True
                else:
                    has_unknown_costs = True

                if maximum is not None:
                    estimated_maximum += maximum
                else:
                    has_unknown_costs = True

            if not has_known_costs:
                warning = (
                    "The activity budget could not be reliably evaluated "
                    "because no comparable activity prices are available."
                )
                if warning not in outline.warnings:
                    outline.warnings.append(warning)


            elif estimated_minimum > activity_budget:
                costs_to_fix =[]
                
                for activity in assigned_activities:
                    minimum, maximum, unknown = _get_activity_cost_range(
                        activity=activity,
                        target_currency=target_currency,
                        traveler_count=traveler_count,
                    )
                    if minimum>0:
                        costs_to_fix.append(
                            f"- {activity.name} | "
                            f"preference={activity.preference} | "
                            f"minimum={minimum} | "
                            f"maximum={maximum} | "
                            f"unknown={unknown}"
                        )

                    logger.info(
                        "Budget item | %s | preference=%s | "
                        "minimum=%s | maximum=%s | unknown=%s",
                        activity.name,
                        activity.preference,
                        minimum,
                        maximum,
                        unknown,
                    )

                raise ItineraryGenerationError(
                    f"The minimum known activity cost "
                    f"({estimated_minimum:.2f} {target_currency}) "
                    f"exceeds the available activity budget "
                    f"({activity_budget:.2f} {target_currency}). "
                    "Redistribute activities to fit the budget."
                    "Costs Information:\n"
                    + "\n".join(costs_to_fix)
                        
                  
                )

            else:
                if estimated_maximum > activity_budget:
                    warning = (
                        f"The estimated activity cost may exceed the "
                        f"available budget of {activity_budget:.2f} "
                        f"{target_currency}. The known minimum is "
                        f"{estimated_minimum:.2f} {target_currency}, "
                        f"but the estimated maximum is "
                        f"{estimated_maximum:.2f} {target_currency}."
                    )
                    if warning not in outline.warnings:
                        outline.warnings.append(warning)

                if has_unknown_costs:
                    warning = (
                        "Some activity costs are unknown or could not "
                        "be converted. The budget assessment is incomplete."
                    )
                    if warning not in outline.warnings:
                        outline.warnings.append(warning)

                logger.info(
                    "Activity budget assessment: minimum %.2f, "
                    "maximum %.2f, budget %.2f %s.",
                    estimated_minimum,
                    estimated_maximum,
                    activity_budget,
                    target_currency,
                )



    # 10. Warn when high-priority activities remain unplanned.
    activities_by_id = {
        activity.id: activity
        for activity in planning_input.activities
    }

    unplanned_high_priority = [
        activity_id
        for activity_id in unplanned_ids
        if activities_by_id[activity_id].preference == Preference.ABSOLUTELY
    ]

    if unplanned_high_priority:
        warning = (
            "High-priority activities were left unplanned: "
            f"{unplanned_high_priority}."
        )

        if warning not in outline.warnings:
            outline.warnings.append(warning)

        logger.warning(warning)

    logger.info(
        "Itinerary outline validated: %d days, %d assigned activities, "
        "%d unplanned activities.",
        len(outline.days),
        len(assigned_activity_ids),
        len(unplanned_ids),
    )

    return outline

def _validate_generated_day(
    day_plan: DayPlan,
    planning_input: ItineraryPlanningInput,
    day_outline: DayOutline,
    previous_days: list[DayPlan] | None = None,
) -> DayPlan:
    """Validate and enrich a generated daily schedule."""

    # 1. Validate the date.
    if day_plan.date != day_outline.date:
        raise ValueError(
            f"Generated day has date {day_plan.date}, "
            f"but the outline specifies {day_outline.date}."
        )

    activities_by_id = {
        activity.id: activity
        for activity in planning_input.activities
    }

    assigned_activity_ids = set(day_outline.activity_ids)
    previous_activity_ids = {
        item.activity_id
        for previous_day in (previous_days or [])
        for item in previous_day.items
        if item.item_type == ItineraryItemType.ACTIVITY
        and item.activity_id is not None
    }

    # 2. Validate the outline itself against the supplied activities.
    unknown_assigned_ids = (
        assigned_activity_ids - set(activities_by_id)
    )

    if unknown_assigned_ids:
        raise ValueError(
            "The daily outline contains unknown activity IDs: "
            + ", ".join(sorted(unknown_assigned_ids))
        )

    # 3. Validate activity references and enrich schedule items.
    scheduled_activity_ids: list[str] = []

    for item in day_plan.items:

        if item.item_type == ItineraryItemType.ACTIVITY:

            if not item.activity_id:
                raise ValueError(
                    f"Activity '{item.title}' has no activity_id."
                )

            activity_id = item.activity_id

            if activity_id not in activities_by_id:
                raise ValueError(
                    f"Unknown activity_id: {activity_id}"
                )

            if activity_id not in assigned_activity_ids:
                raise ValueError(
                    f"Activity '{activity_id}' was not assigned "
                    f"to {day_plan.date} in the itinerary outline."
                )

            if activity_id in previous_activity_ids:
                raise ValueError(
                    f"Activity '{activity_id}' was already scheduled "
                    "on a previous day."
                )

            if activity_id in scheduled_activity_ids:
                raise ValueError(
                    f"Activity '{activity_id}' appears more than "
                    "once on {day_plan.date}."
                )

            scheduled_activity_ids.append(activity_id)

            # Reuse information from the original activity.
            activity = activities_by_id[activity_id]

            item.source_url = item.source_url or activity.source_url
            item.booking_url = item.booking_url or activity.booking_url

            item.location = (
                item.location
                or activity.address
                or activity.location
            )

            item.latitude = (
                item.latitude
                if item.latitude is not None
                else activity.latitude
            )

            item.longitude = (
                item.longitude
                if item.longitude is not None
                else activity.longitude
            )

        elif item.activity_id is not None:
            raise ValueError(
                f"Only ACTIVITY items can reference activity_id. "
                f"Invalid reference in '{item.title}'."
            )

    # 4. Check that every assigned activity was scheduled.
    missing_activity_ids = (
        assigned_activity_ids - set(scheduled_activity_ids)
    )

    if missing_activity_ids:
        missing_names = [
            activities_by_id[activity_id].name
            for activity_id in sorted(missing_activity_ids)
        ]

        raise ValueError(
            f"The following activities assigned to {day_plan.date} "
            f"were not scheduled: {', '.join(missing_names)}."
        )

    logger.info(
        "Validated daily schedule for %s: %d/%d assigned activities scheduled.",
        day_plan.date,
        len(scheduled_activity_ids),
        len(assigned_activity_ids),
    )

    return day_plan

def _get_activity_price_range(
    activity: Activity,
    target_currency: str,
) -> tuple[float | None, float | None]:
    """Return the reliable per-person price range in the target currency."""

    pricing = activity.pricing

    if pricing is None or pricing.status == "unknown":
        return None, None

    if pricing.status == "free":
        return 0.0, 0.0

    option_ranges = []
    has_unknown_option = False

    for option in pricing.options:

        if not option.mandatory:
            continue

        if option.pricing_basis != "per_person":
            has_unknown_option = True
            continue

        # Only per-person prices can be used directly.
        if option.pricing_basis != "per_person":
            has_unknown_option = True
            continue

        representation = next(
            (
                price
                for price in option.representations
                if (
                    price.converted_currency == target_currency
                    and price.conversion_status
                    in {"converted", "same_currency"}
                )
            ),
            None,
        )

        if representation is None:
            has_unknown_option = True
            continue

        minimum = representation.converted_minimum
        maximum = representation.converted_maximum

        if minimum is None or maximum is None:
            has_unknown_option = True
            continue

        option_ranges.append((minimum, maximum))

    if not option_ranges:
        return None, None

    # Price options are alternatives, not additive costs.
    minimum = min(
        price_minimum
        for price_minimum, _ in option_ranges
    )

    maximum = max(
        price_maximum
        for _, price_maximum in option_ranges
    )

    # An unknown alternative could be cheaper than the known options.
    # Do not claim a reliable minimum in that case.
    '''if has_unknown_option:
        minimum = None'''

    if pricing.status == "partially_free":
        minimum = 0.0

    return minimum, maximum


def _enrich_activity_item_cost(
    item: ItineraryItem,
    activity: Activity,
    target_currency: str | None,
    traveler_count: int,
) -> None:
    """Populate an itinerary item with verified activity costs."""

    # Clear model-generated cost estimates.
    item.currency = None
    item.estimated_cost_per_person = None
    item.estimated_cost_total = None
    item.estimated_cost_per_person_minimum = None
    item.estimated_cost_per_person_maximum = None
    item.estimated_cost_total_minimum = None
    item.estimated_cost_total_maximum = None

    if not target_currency:
        return

    minimum, maximum = _get_activity_price_range(
        activity=activity,
        target_currency=target_currency.upper(),
    )

    if minimum is None and maximum is None:
        return

    item.currency = target_currency.upper()

    item.estimated_cost_per_person_minimum = minimum
    item.estimated_cost_per_person_maximum = maximum

    if minimum is not None:
        item.estimated_cost_total_minimum = (
            minimum * traveler_count
        )

    if maximum is not None:
        item.estimated_cost_total_maximum = (
            maximum * traveler_count
        )

    # Populate scalar fields only when the price is exact.
    if minimum is not None and minimum == maximum:
        item.estimated_cost_per_person = minimum
        item.estimated_cost_total = minimum * traveler_count


def _validate_generated_itinerary(
    itinerary: Itinerary,
    planning_input: ItineraryPlanningInput,
) -> Itinerary:
    """Validate and enrich the generated itinerary."""

    preferences = planning_input.preferences

    traveler_count = preferences.adults + preferences.children

    target_currency = (
        preferences.currency.split(" - ")[0].strip() or "EUR"
    ).upper()

    # Reject mismatches before restoring canonical values.
    if itinerary.destination != planning_input.destination:
        raise ValueError(
            "The generated itinerary has an unexpected destination."
        )

    if itinerary.timezone != planning_input.timezone:
        raise ValueError(
            "The generated itinerary has an unexpected timezone."
        )

    if itinerary.start_date != preferences.arrival_date:
        raise ValueError(
            "The generated itinerary has an unexpected start date."
        )

    if itinerary.end_date != preferences.departure_date:
        raise ValueError(
            "The generated itinerary has an unexpected end date."
        )

    itinerary.destination = planning_input.destination
    itinerary.timezone = planning_input.timezone

    activities_by_id = {
        activity.id: activity
        for activity in planning_input.activities
    }

    scheduled_activity_ids: list[str] = []
    seen_activity_ids: set[str] = set()


    # Validate activity references and enrich items with
    # information already available in the original activity data.
    for day in itinerary.days:

        valid_items = []
        _validate_schedule_overlaps(day.items)

        for item in day.items:


            if item.start_time > item.end_time:
                raise ValueError(
                    f"{item.title} schaduled with with end time before start time."
                )

            

            if item.item_type == ItineraryItemType.ACTIVITY:

                if not item.activity_id:
                    raise ValueError(
                        f"Activity '{item.title}' has no activity_id."
                    )

                activity = activities_by_id.get(item.activity_id)

                if activity is None:
                    raise ValueError(
                        f"Unknown activity_id: {item.activity_id}"
                    )

                # Remove duplicate activities instead of failing
                # the entire itinerary generation.
                if item.activity_id in seen_activity_ids:
                    logger.warning(
                        "Removing duplicated activity: %s",
                        activity.name,
                    )
                    itinerary.warnings.append(
                        f"Activity '{activity.name}' appeared more "
                        "than once in the generated schedule. "
                        "The duplicate occurrence was removed."
                    )
                    continue

                seen_activity_ids.add(item.activity_id)
                scheduled_activity_ids.append(item.activity_id)

                # Reuse information from the original activity.
                item.source_url = (
                    item.source_url or activity.source_url
                )

                item.booking_url = (
                    item.booking_url or activity.booking_url
                )

                item.location = (
                    item.location
                    or activity.address
                    or activity.location
                )

                item.latitude = (
                    item.latitude
                    if item.latitude is not None
                    else activity.latitude
                )

                item.longitude = (
                    item.longitude
                    if item.longitude is not None
                    else activity.longitude
                )

                _enrich_activity_item_cost(
                    item=item,
                    activity=activity,
                    target_currency=target_currency,
                    traveler_count=traveler_count,
                )

            elif item.activity_id is not None:
                raise ValueError(
                    f"Only ACTIVITY items can reference activity_id. "
                    f"Invalid reference in '{item.title}'."
                )

            valid_items.append(item)


        day.items = valid_items

    # Aggregate scheduled activity costs for the entire trip.
    activity_items = [
        item
        for day in itinerary.days
        for item in day.items
        if item.item_type == ItineraryItemType.ACTIVITY
    ]

    if activity_items:
        per_person_minimums = [
            item.estimated_cost_per_person_minimum
            for item in activity_items
        ]
        per_person_maximums = [
            item.estimated_cost_per_person_maximum
            for item in activity_items
        ]

        total_minimums = [
            item.estimated_cost_total_minimum
            for item in activity_items
        ]
        total_maximums = [
            item.estimated_cost_total_maximum
            for item in activity_items
        ]

        itinerary.activity_costs_incomplete = any(
            value is None
            for values in (
                per_person_minimums,
                per_person_maximums,
            )
            for value in values
        )

        itinerary.currency = target_currency

        itinerary.estimated_cost_per_person_minimum = (
            sum(per_person_minimums)
            if all(value is not None for value in per_person_minimums)
            else None
        )

        itinerary.estimated_cost_per_person_maximum = (
            sum(per_person_maximums)
            if all(value is not None for value in per_person_maximums)
            else None
        )

        itinerary.estimated_cost_total_minimum = (
            sum(total_minimums)
            if all(value is not None for value in total_minimums)
            else None
        )

        itinerary.estimated_cost_total_maximum = (
            sum(total_maximums)
            if all(value is not None for value in total_maximums)
            else None
        )

        # Populate scalar values using the minimum estimate when available.
        itinerary.estimated_cost_per_person = (
            itinerary.estimated_cost_per_person_minimum 
            if itinerary.estimated_cost_per_person_minimum is not None
            else itinerary.estimated_cost_per_person_maximum
        )
        
        itinerary.estimated_cost_total = (
            itinerary.estimated_cost_total_minimum
            if itinerary.estimated_cost_total_minimum is not None
            else itinerary.estimated_cost_total_maximum
        )
            
        
        # Perform a final activity budget validation.
        activity_budget = _calculate_activities_budget(preferences)

        if activity_budget is not None and activity_items:
            minimum = itinerary.estimated_cost_total_minimum
            maximum = itinerary.estimated_cost_total_maximum

            if minimum is not None and minimum > activity_budget:
                raise ItineraryGenerationError(
                    f"The final scheduled activity cost "
                    f"({minimum:.2f} {target_currency}) exceeds "
                    f"the available activity budget "
                    f"({activity_budget:.2f} {target_currency})."
                )
            

            if maximum is not None and maximum > activity_budget:
                warning = (
                    f"The final estimated activity cost may exceed "
                    f"the available activity budget of "
                    f"{activity_budget:.2f} {target_currency}. "
                    f"The estimated maximum is "
                    f"{maximum:.2f} {target_currency}."
                )

                if warning not in itinerary.warnings:
                    itinerary.warnings.append(warning)
    
    else:
        itinerary.currency = target_currency
        itinerary.activity_costs_incomplete = False
        itinerary.estimated_cost_per_person_minimum = None
        itinerary.estimated_cost_per_person_maximum = None
        itinerary.estimated_cost_total_minimum = None
        itinerary.estimated_cost_total_maximum = None
        itinerary.estimated_cost_per_person = None
        itinerary.estimated_cost_total = None   

    # Validate unplanned activity references.
    known_activity_ids = {
        activity.id
        for activity in planning_input.activities
        if activity.suggested_item_type != "meal"
    }
    unplanned_ids = itinerary.unplanned_activity_ids

    if len(unplanned_ids) != len(set(unplanned_ids)):
        raise ValueError(
            "unplanned_activity_ids contains duplicate IDs."
        )

    unknown_unplanned_ids = set(unplanned_ids) - known_activity_ids

    if unknown_unplanned_ids:
        raise ValueError(
            "Unknown IDs in unplanned_activity_ids: "
            + ", ".join(sorted(unknown_unplanned_ids))
        )

    scheduled_ids = set(scheduled_activity_ids)
    unplanned_set = set(unplanned_ids)

    # Ensure that every selected activity is accounted for.
    unaccounted_ids = known_activity_ids - scheduled_ids - unplanned_set

    if unaccounted_ids:
        missing_ids = [
            activity.id
            for activity in planning_input.activities
            if activity.id in unaccounted_ids
        ]

        itinerary.unplanned_activity_ids.extend(missing_ids)

        missing_names = [
            activities_by_id[activity_id].name
            for activity_id in missing_ids
        ]

        itinerary.warnings.append(
            "The following activities were not explicitly classified "
            "by the itinerary model and were added to the unplanned "
            "activities list: "
            + ", ".join(missing_names)
        )

    # Explicitly identify information that still needs research.
    has_unresearched_meals = any(
        item.item_type == ItineraryItemType.MEAL
        and item.meal_details
        and item.meal_details.restaurant is None
        for day in itinerary.days
        for item in day.items
    )

    if has_unresearched_meals:
        itinerary.warnings.append(
            "Restaurant names, addresses, prices and opening hours "
            "have not yet been researched."
        )

    logger.info(
        "Itinerary validation completed: %d scheduled activities, "
        "%d unplanned activities.",
        len(scheduled_activity_ids),
        len(itinerary.unplanned_activity_ids),
    )

    return itinerary



def _review_itinerary(
    model: ChatOpenAI,
    itinerary: Itinerary,
    planning_input: ItineraryPlanningInput,
) -> _ItineraryReview:
    """Ask the model to check semantic consistency without rewriting the itinerary."""

    reviewer = model.with_structured_output(
        _ItineraryReview,
        method="function_calling",
    )

    review_prompt = """
You are a strict itinerary quality reviewer.
Compare the proposed itinerary with the original planning data.
Do not rewrite the itinerary. Return only the review result.

Mark is_valid=false for material issues, including:
- Activity IDs that do not exactly match supplied activity IDs.
- Activities scheduled on weekdays when they are explicitly closed.
- Activities scheduled before opening or after closing time.
- Visits whose complete duration does not fit within opening hours.
- Opening hours taken from the wrong weekday.
- Date-specific or seasonal closures that were ignored.
- Duplicate scheduled activities.
- Activities that are neither scheduled nor explicitly included in
  unplanned_activity_ids.
- Destination, timezone, or dates that conflict with the input.
- Schedule conflicts with arrival/departure times or user preferences.
- Unsupported invented facts: hotels, addresses, prices, opening hours,
  routes, travel durations, or restaurant details.
- Meals without MealDetails, or fabricated restaurant information.
- Material conflicts with accessibility, walking limits, or budget.

- BUDGET VALIDATION RULE (MANDATORY):
  Compare the total minimum estimated cost for the entire group against
  the available activities budget.

  The budget is valid if:
      total_minimum_cost <= activities_budget

  The total maximum estimated cost MUST NOT be used to reject the itinerary.

  If:
      total_minimum_cost <= activities_budget
      AND total_maximum_cost > activities_budget

  The itinerary MUST remain valid regarding the budget.
  You may report the maximum estimated cost as a non-blocking warning,
  but you MUST NOT set is_valid=false because of this difference.

  Reject the itinerary for budget reasons ONLY if:
      total_minimum_cost > activities_budget

  Example:
      Activities budget: 1000 DKK
      Minimum estimated cost: 920 DKK
      Maximum estimated cost: 1020 DKK

      Result: Budget is VALID.
      Do NOT report a budget conflict as a validation issue.

- UNPLANNED ACTIVITIES RULE:
  Do not reject the itinerary merely because some supplied activities
  are not scheduled.

  Activities may legitimately remain unplanned due to:
  - Limited trip duration.
  - Budget constraints.
  - Geographic distance or transportation feasibility.
  - Opening hours or seasonal availability.
  - Scheduling conflicts.
  - Overall itinerary balance and feasibility.
  - Become a ItineraryItemType.MEAL activity

All supplied activity IDs must, however, be accounted for:
each activity must either be scheduled, included in
unplanned_activity_ids, or became ItineraryItemType.MEAL.

Only activities whose suggested_item_type is not "meal"
must be accounted for through scheduled ACTIVITY items
or unplanned_activity_ids.

Activities whose suggested_item_type is "meal" are excluded
from activity allocation and unplanned activity validation.
They may be used as meal inspiration, but must not be counted
as scheduled attractions or activity budget items.

Do not require every activity to be scheduled, even when its
preference is ABSOLUTELY.

Treat ABSOLUTELY as a strong prioritisation signal, not a mandatory
scheduling requirement.

You may report high-priority unplanned activities as non-blocking
warnings, but MUST NOT set is_valid=false solely because they
were not scheduled.

For every ACTIVITY item, compare:
1. The actual calendar date and weekday.
2. The original activity opening hours for that weekday.
3. The scheduled start_time and end_time.
4. The estimated visit duration.

Do not reject an activity solely because opening hours are unknown.
Instead, check whether the itinerary includes an appropriate warning.
Never accept a schedule that contradicts explicitly supplied opening hours.

Do not reject correctly unknown/null optional information or warnings
that explain what still needs research.

If valid, return is_valid=true and issues=[].
If invalid, return concise, actionable corrections in issues.
"""

    messages = [
        SystemMessage(content=review_prompt),
        HumanMessage(
            content=(
                "ORIGINAL PLANNING DATA:\n"
                f"{format_planning_input(planning_input)}\n\n"
                "PROPOSED ITINERARY:\n"
                f"{itinerary.model_dump_json(indent=2)}"
            )
        ),
    ]

    review = reviewer.invoke(messages)
    if not isinstance(review, _ItineraryReview):
        review = _ItineraryReview.model_validate(review)
    return review

def _build_planne_outliner_generation_messages(
    planning_input: ItineraryPlanningInput,
    budget: float,
    currency: str,
    activities_prices: list[dict],
    activities_open_hours: list[dict],
    previous_issues: list[str] | None = None,
) -> list:
    """Build generation messages, including feedback from a failed attempt."""

    schema_json = json.dumps(
        ItineraryOutline.model_json_schema(),
        ensure_ascii=False,
        indent=2,
    )

    budget_text = (
        f"{budget:.2f} {currency}"
        if budget is not None
        else "Not specified"
    )

    user_content = (
        "Generate a travel itinerary outline using the "
        "following planning data.\n\n"

        "Return an object matching the supplied schema.\n\n"

        "ACTIVITY BUDGET:\n"
        f"Total budget: {budget_text}\n"
        "Budget applies to the entire travel group.\n\n"

        "ACTIVITY PRICES:\n"
        + "\n".join(
            f"- {price}" for price in activities_prices
        )
        + "\n\n"

        "ACTIVITY OPEN HOURS AND DURATION:\n"
        + "\n".join(
            f"- {price}" for price in activities_open_hours
        )
        + "\n\n"

        "OUTPUT SCHEMA:\n"
        f"{schema_json}\n\n"

        "PLANNING DATA:\n"
        f"{format_planning_input(planning_input)}"
    )

    if previous_issues:
        user_content += (
            "\n\nPREVIOUS ATTEMPT VALIDATION FEEDBACK:\n"
            "The previous itinerary was rejected. "
            "Correct every issue listed below.\n\n"
            + "\n".join(
                f"- {issue}" for issue in previous_issues
            )
        )

    return [
        SystemMessage(
            content=build_planne_outline_prompt()
        ),
        HumanMessage(content=user_content),
    ]



def _build_daily_schedule_generation_messages(
    planning_input: ItineraryPlanningInput,
    itinerary_outline: ItineraryOutline,
    day_outline: DayOutline,
    activities_open_hours: list[dict],
    previous_days: list[DayPlan] | None = None,
    previous_issues: list[str] | None = None,
) -> list:
    """Build messages for generating one day's detailed schedule."""

    user_content = (
        "Generate a detailed, time-based schedule for ONE day of the trip.\n\n"
        "Use the complete itinerary outline to understand how activities "
        "are distributed across the trip. However, generate items ONLY "
        "for the date specified in the current day outline.\n\n"
        "Do not schedule activities assigned to other dates. "
        "Do not omit activities assigned to the current date unless "
        "there is a valid reason, which must be explained.\n\n"
        "Keep descriptions concise (1-2 sentences), use at most 3 "
        "highlights per activity, and avoid unnecessary free-time "
        "or transport items.\n\n"
        "PLANNING DATA:\n"
        f"{format_planning_input(planning_input)}\n\n"
        "COMPLETE ITINERARY OUTLINE:\n"
        f"{itinerary_outline.model_dump_json(indent=2)}\n\n"
        "CURRENT DAY OUTLINE:\n"
        f"{day_outline.model_dump_json(indent=2)}"
        "ACTIVITY OPEN HOURS AND DURATION:\n"
        + "\n".join(
            f"- {price}" for price in activities_open_hours
        )
        + "\n\n"
    )

    if previous_days:
        previous_days_json = json.dumps(
            [
                day.model_dump(mode="json")
                for day in previous_days
            ],
            ensure_ascii=False,
            indent=2,
        )

        user_content += (
            "\n\nPREVIOUSLY GENERATED DAYS:\n"
            "Use these schedules to maintain continuity, avoid repetition, "
            "and consider the locations and activities already covered.\n"
            f"{previous_days_json}"
        )

    if previous_issues:
        user_content += (
            "\n\n"
            "PREVIOUS SCHEDULING VALIDATION ERRORS:\n"
            "The previous schedule was rejected. Correct the reported "
            "issues in the current day whenever they apply to this date "
            "and its assigned activities.\n\n"
            "For opening-hours conflicts:\n"
            "- Recheck the actual calendar date and weekday.\n"
            "- Recheck the original opening hours for that weekday.\n"
            "- Recalculate the complete visit duration.\n"
            "- Choose another valid time on the same date if possible.\n"
            "- If no valid time exists, do not schedule the activity "
            "outside opening hours. Explain the conflict.\n"
            "- Do not change the overall activity allocation.\n\n"
            "VALIDATION ERRORS:\n"
            + "\n".join(f"- {issue}" for issue in previous_issues)
        )

    return [
        SystemMessage(content=build_daily_schedule_prompt()),
        HumanMessage(content=user_content),
    ]

def _calculate_activities_budget(
    preferences: TripPreferences,
) -> float | None:
    """Calculate the budget available for activities."""

    if preferences.activities_budget is not None:
        return preferences.activities_budget

    total_budget = preferences.total_budget

    if total_budget is None:
        return None

    food_budget = preferences.food_budget
    accommodation_budget = preferences.accommodation_budget

    if food_budget is not None and accommodation_budget is not None:
        return total_budget - food_budget - accommodation_budget

    if food_budget is not None:
        return (total_budget - food_budget) / 2

    if accommodation_budget is not None:
        return (total_budget - accommodation_budget) / 2

    return total_budget / 3


def _generate_itinerary_outline(
    model: ChatOpenAI,
    planning_input: ItineraryPlanningInput,
    currency: str,
    previous_issues: list[str] = [],
) -> ItineraryOutline:

    activities_prices=[]
    activities_open_hours=[]
    for activity in planning_input.activities:
        minimum, maximum, unknown = _get_activity_cost_range(
            activity=activity,
            target_currency=currency,
            traveler_count=planning_input.preferences.adults+planning_input.preferences.children,
        )
        activities_prices.append({
            "activity_id": activity.id,
            "name": activity.name,
            "minimum_group_cost": minimum,
            "maximum_group_cost": maximum,
            "cost_unknown_or_incomplete": unknown,
            "currency": currency,
        })

        activities_open_hours.append({
            "activity_id": activity.id,
            "name": activity.name,
            "opening_hours": activity.opening_hours,
            "estimated_duration_hours": activity.estimated_duration_hours,
        })


    budget = _calculate_activities_budget(
        planning_input.preferences
    )

    if budget is not None and budget < 0:
        raise ValueError(
            "The allocated budgets exceed the total trip budget."
        )
    
    

    

    structured_model = model.with_structured_output(
        ItineraryOutline,
        method="function_calling",
    )


    for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1):
        logger.info(
            "Generating itinerary outline, attempt %d/%d.",
            attempt,
            MAX_GENERATION_ATTEMPTS,
        )

        try:
            messages = _build_planne_outliner_generation_messages(
                planning_input=planning_input,
                budget=budget,
                currency=currency,
                activities_prices=activities_prices,
                activities_open_hours=activities_open_hours,
                previous_issues=previous_issues or None,
            )

            outline = structured_model.invoke(messages)

            outline = _validate_itinerary_outline(
                outline=outline,
                planning_input=planning_input,
            )

            logger.info(
                "Successfully generated itinerary outline on attempt %d.",
                attempt,
            )

            return outline

        except Exception as attempt_error:
            previous_issues = [
                "PREVIOUS ATTEMPT VALIDATION FEEDBACK"

                "The previous itinerary outline failed validation."

                "You MUST treat the following validation issues as mandatory corrections, not optional suggestions."

                "Review the previous result, if applicable, identify which activities caused the budget constraint to fail, and revise the activity allocation accordingly."

                "Do not simply regenerate a similar itinerary. You must make concrete changes to the selected activities, prioritising free and lower-cost alternatives while preserving the traveller's most important preferences."

                "The revised outline must satisfy the budget constraint before it is returned."
                f"Attempt {attempt} failed: {attempt_error}"
            ]

            logger.warning(
                "Itinerary outline generation failed on attempt %d/%d: %s",
                attempt,
                MAX_GENERATION_ATTEMPTS,
                attempt_error,
                exc_info=True,
            )

    raise ItineraryGenerationError(
        f"Could not generate a valid itinerary outline after "
        f"{MAX_GENERATION_ATTEMPTS} attempts. "
        f"Last issues: {'; '.join(previous_issues)}"
    )

def _generate_daily_schedule(
    model: ChatOpenAI,
    planning_input: ItineraryPlanningInput,
    itinerary_outline: ItineraryOutline,
    day_outline: DayOutline,
    previous_days: list[DayPlan] | None = None,
    previous_issues: list[str] | None = None,
) -> DayPlan:
    """Generate and validate one daily schedule, retrying if necessary."""

    previous_issues = list(previous_issues or [])

    structured_model = model.with_structured_output(
        DayPlan,
        method="function_calling",
    )

    for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1):
        logger.info(
            "Generating daily schedule for %s, attempt %d/%d.",
            day_outline.date,
            attempt,
            MAX_GENERATION_ATTEMPTS,
        )

        try:

            activities_open_hours=[]
            for activity in planning_input.activities:
                
                if activity.id in day_outline.activity_ids:

                    activities_open_hours.append({
                        "activity_id": activity.id,
                        "name": activity.name,
                        "opening_hours": activity.opening_hours,
                        "estimated_duration_hours": activity.estimated_duration_hours,
                    })

            messages = _build_daily_schedule_generation_messages(
                planning_input=planning_input,
                itinerary_outline=itinerary_outline,
                day_outline=day_outline,
                activities_open_hours=activities_open_hours,
                previous_days=previous_days,
                previous_issues=previous_issues or None,
            )

            day_plan = structured_model.invoke(messages)

            # Validate the generated day against its assigned activities.
            day_plan = _validate_generated_day(
                day_plan=day_plan,
                planning_input=planning_input,
                day_outline=day_outline,
                previous_days=previous_days,
            )

            logger.info(
                "Successfully generated daily schedule for %s "
                "with %d schedule items on attempt %d.",
                day_outline.date,
                len(day_plan.items),
                attempt,
            )

            return day_plan

        except Exception as attempt_error:
            previous_issues = [
                f"Attempt {attempt} failed: {attempt_error}"
            ]

            logger.warning(
                "Daily schedule generation for %s failed "
                "on attempt %d/%d: %s",
                day_outline.date,
                attempt,
                MAX_GENERATION_ATTEMPTS,
                attempt_error,
                exc_info=True,
            )

    raise ItineraryGenerationError(
        f"Could not generate a valid daily schedule for "
        f"{day_outline.date} after {MAX_GENERATION_ATTEMPTS} attempts. "
        f"Last issues: {'; '.join(previous_issues)}"
    )

def _debug_activity_prices(
    activities: list[Activity],
    target_currency: str | None = None,
) -> None:
    """Print activity pricing information for debugging."""

    print("\n" + "=" * 80)
    print("ACTIVITY PRICING DEBUG")
    print("=" * 80)

    for activity in activities:
        print(f"\nActivity: {activity.name}")
        print(f"ID: {activity.id}")
        print(f"Pricing status: {activity.pricing.status if activity.pricing else None}")

        if not activity.pricing:
            print("No pricing information.")
            continue

        for option_index, option in enumerate(
            activity.pricing.options,
            start=1,
        ):
            print(f"\n  Option {option_index}")
            print(f"  Description: {option.description}")
            print(f"  Pricing basis: {option.pricing_basis}")
            print(f"  Confidence: {option.confidence}")
            print(f"  Mandatory: {option.mandatory}")

            for representation in option.representations:
                print(
                    f"    Original: "
                    f"{representation.minimum} - "
                    f"{representation.maximum} "
                    f"{representation.currency}"
                )

                print(
                    f"    Converted: "
                    f"{representation.converted_minimum} - "
                    f"{representation.converted_maximum} "
                    f"{representation.converted_currency}"
                )

                print(
                    f"    Conversion status: "
                    f"{representation.conversion_status}"
                )

                print(
                    f"    Exchange rate: "
                    f"{representation.exchange_rate}"
                )

                if target_currency:
                    print(
                        f"    Matches target currency "
                        f"({target_currency}): "
                        f"{representation.converted_currency == target_currency}"
                    )

    print("\n" + "=" * 80)


def _get_unscheduled_activities(
    activities: list[Activity],
    itinerary: Itinerary,
) -> dict[Preference, list[Activity]]:
    """Return selected activities that were not scheduled, grouped by priority."""

    scheduled_ids = {
        item.activity_id
        for day in itinerary.days
        for item in day.items
        if (
            item.item_type == ItineraryItemType.ACTIVITY
            and item.activity_id is not None
        )
    }

    priority_order = [
        Preference.ABSOLUTELY,
        Preference.SOUNDS_GOOD,
        Preference.MAYBE,
    ]

    unscheduled = {
        preference: []
        for preference in priority_order
    }

    for activity in activities:
        if (
            activity.suggested_item_type != "meal"
            and activity.id not in scheduled_ids
            and activity.preference is not None
        ):
            unscheduled[activity.preference].append(activity)

    return unscheduled


def generate_itinerary(
    planning_input: ItineraryPlanningInput,
) -> Iterator[str | Itinerary]:
    """Generate, validate and assemble a complete itinerary, yielding progress updates."""

    logger.info(
        "Generating itinerary for %s",
        planning_input.destination,
    )

    try:

        previous_issues: list[str] = []
        
        model = _build_chat_model()

        yield "Researching activity prices..."

        priced_activities = extract_activity_pricing(
            llm=model,
            activities=planning_input.activities,
        )

        yield "Converting prices to your selected currency..."

        target_currency = (
            planning_input.preferences.currency.split(" - ")[0].strip() or "EUR"
        ).upper()

        converted_activities = convert_activity_pricing(
            activities=priced_activities,
            target_currency=target_currency,
        )

        planning_input = planning_input.model_copy(
            update={"activities": converted_activities}
        )

        review: _ItineraryReview | None = None
        itinerary: Itinerary | None = None

        for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1 + 2):
                
            try :

                logger.info(
                    f'''Starting activity distribution, attempt {attempt}/
                    {MAX_GENERATION_ATTEMPTS + 2}. \n
                    Planning the distribution of activities across your trip'''
                )
                # 1. Generate and validate the complete activity allocation.
                yield (f'''Starting activity distribution, attempt {attempt}/
                                {MAX_GENERATION_ATTEMPTS + 2}. \n
                                Planning the distribution of activities across your trip''')

                itinerary_outline = _generate_itinerary_outline(
                    model=model,
                    planning_input=planning_input,
                    currency = target_currency,
                    previous_issues = previous_issues,
                )

                print("#...........................")

                print("\n### ACTIVITY DISTRIBUTION - debbuging ###")

                activities_by_id = {
                    activity.id: activity
                    for activity in planning_input.activities
                }

                for day in itinerary_outline.days:
                    print(f"\nDate: {day.date}")

                    for activity_id in day.activity_ids:
                        activity = activities_by_id.get(activity_id)

                        if activity is None:
                            print(f"  Activity ID not found: {activity_id}")
                            continue

                        print(
                            f"  {activity.name} | "
                            f"ID: {activity.id} | "
                            f"Status: {activity.pricing.status if activity.pricing else 'No pricing'}"
                        )

                        _debug_activity_prices(
                            [activity],
                            target_currency,
                        )

                print("#..................")

                


                # 2. Generate each daily schedule independently.
                generated_days: list[DayPlan] = []
                total_days = len(itinerary_outline.days)

                for index, day_outline in enumerate(
                    itinerary_outline.days,
                    start=1,
                ):
                    yield (
                        f"Generating daily schedule: "
                        f"day {index}/{total_days} "
                        f"({day_outline.date.strftime('%d %b %Y')})"
                    )

                    day_plan = _generate_daily_schedule(
                        model=model,
                        planning_input=planning_input,
                        itinerary_outline=itinerary_outline,
                        day_outline=day_outline,
                        previous_days=generated_days,
                        previous_issues=previous_issues,
                    )

                    generated_days.append(day_plan)

                # 3. Assemble the complete itinerary.
                yield "Assembling your complete itinerary..."

                itinerary = Itinerary(
                    destination=planning_input.destination,
                    timezone=planning_input.timezone,
                    start_date=planning_input.preferences.arrival_date,
                    end_date=planning_input.preferences.departure_date,
                    days=generated_days,
                    unplanned_activity_ids=itinerary_outline.unplanned_activity_ids,
                    warnings=itinerary_outline.warnings,
                )

                # 4. Validate the complete itinerary locally.
                yield "Validating your itinerary..."

                itinerary = _validate_generated_itinerary(
                    itinerary=itinerary,
                    planning_input=planning_input,
                )

                if itinerary is None:
                    raise ItineraryGenerationError(
                        "Could not generate a valid itinerary after all attempts."
                    )

                # 5. Perform the final semantic review.
                yield "Reviewing itinerary consistency..."

                review = _review_itinerary(
                    model=model,
                    itinerary=itinerary,
                    planning_input=planning_input,
                )

                if not review.is_valid:
                    previous_issues = review.issues
                    raise ItineraryGenerationError(
                        "; ".join(review.issues)
                    )

                
            
            except ItineraryGenerationError as issue:
                if review is not None and not review.is_valid:
                    previous_issues = list(review.issues)
                else:
                    previous_issues = [str(issue)]
    
                logger.warning(
                    f'''Itinerary generation failed 
                    on attempt {attempt}/{MAX_GENERATION_ATTEMPTS}.
                    Issue: {issue}'''
                )

            else:
                if review.is_valid:
                    break

        if itinerary is None or review is None:
            raise ItineraryGenerationError(
                "Could not generate a valid itinerary after all attempts. "
                + "; ".join(previous_issues)
            )

        if not review.is_valid:
            raise ItineraryGenerationError(
                "The final itinerary did not pass semantic review: "
                + "; ".join(review.issues)
            )

        logger.info(
            "Successfully generated itinerary with %d days and "
            "%d schedule items.",
            len(itinerary.days),
            sum(len(day.items) for day in itinerary.days),
        )

        unscheduled = _get_unscheduled_activities(
        planning_input.activities,
        itinerary)

        activities_by_id = {
            activity.id: activity
            for activity in planning_input.activities
        }

        minimum_total = 0.0
        maximum_total = 0.0
        costs_incomplete = False

        traveler_count = (
            planning_input.preferences.adults
            + planning_input.preferences.children
        )

        for day in itinerary.days:
            for item in day.items:

                if item.item_type != ItineraryItemType.ACTIVITY:
                    continue

                activity = activities_by_id.get(item.activity_id)

                if activity is None:
                    continue

                minimum, maximum, unknown = _get_activity_cost_range(
                    activity=activity,
                    target_currency=target_currency,
                    traveler_count=traveler_count,
                )

                if minimum is not None:
                    minimum_total += minimum or maximum
                else:
                    costs_incomplete = True

                if maximum is not None:
                    maximum_total += maximum or minimum
                else:
                    costs_incomplete = True

        itinerary.estimated_cost_total_minimum = (
            minimum_total 
        )
        itinerary.estimated_cost_total_maximum = (
            maximum_total 
        )
        itinerary.activity_costs_incomplete = costs_incomplete
        yield itinerary, unscheduled

    except ItineraryGenerationError:
        logger.exception(
            "Failed to generate itinerary for %s",
            planning_input.destination,
        )
        raise

    except Exception as exc:
        logger.exception(
            "Unexpected error generating itinerary for %s",
            planning_input.destination,
        )

        raise ItineraryGenerationError(
            f"Could not generate itinerary: {exc}"
        ) from exc
