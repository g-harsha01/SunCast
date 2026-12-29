import unittest
from sun_data import day_lengths, format_interval, format_time, parse_event, timeline_segments


class SunDataTests(unittest.TestCase):
    def test_parse_event_keeps_api_timezone_offset(self):
        parsed = parse_event("2026-06-21T06:30:00+05:30", "UTC")
        self.assertEqual(parsed.utcoffset().total_seconds(), 19800)
        self.assertEqual(format_time("2026-06-21T06:30:00+05:30"), "6:30 AM")

    def test_naive_timestamp_gets_location_timezone(self):
        parsed = parse_event("2026-06-21T06:30:00", "Asia/Kolkata")
        self.assertIsNotNone(parsed.tzinfo)
        self.assertEqual(parsed.utcoffset().total_seconds(), 19800)

    def test_missing_interval_values_are_handled(self):
        self.assertEqual(format_interval(None), "Not available")
        self.assertEqual(format_interval({"begin": None, "end": None}), "Not available")
        self.assertEqual(
            format_interval({"begin": None, "end": "2026-06-21T06:30:00+00:00"}),
            "Until 6:30 AM",
        )

    def test_day_lengths_respect_dst_local_day(self):
        data = {
            "date": "2024-03-10",
            "tzid": "America/New_York",
            "day_length": 43200,
            "sun_status": "normal",
        }
        daylight, total = day_lengths(data)
        self.assertEqual(daylight, 43200)
        self.assertEqual(total, 23 * 3600)

    def test_polar_day_and_night(self):
        common = {"date": "2026-06-21", "tzid": "Arctic/Longyearbyen"}
        self.assertEqual(day_lengths({**common, "sun_status": "midnight_sun"}), (86400, 86400))
        self.assertEqual(day_lengths({**common, "sun_status": "polar_night"}), (0, 86400))

    def test_timeline_uses_api_events_and_is_contiguous(self):
        data = {
            "date": "2026-06-21",
            "tzid": "UTC",
            "sun_status": "normal",
            "astronomical_twilight_begin": "2026-06-21T03:00:00+00:00",
            "nautical_twilight_begin": "2026-06-21T04:00:00+00:00",
            "civil_twilight_begin": "2026-06-21T05:00:00+00:00",
            "sunrise": "2026-06-21T06:00:00+00:00",
            "sunset": "2026-06-21T18:00:00+00:00",
            "civil_twilight_end": "2026-06-21T19:00:00+00:00",
            "nautical_twilight_end": "2026-06-21T20:00:00+00:00",
            "astronomical_twilight_end": "2026-06-21T21:00:00+00:00",
        }
        segments = timeline_segments(data)
        self.assertEqual(segments[0]["phase"], "Night")
        self.assertEqual(segments[-1]["phase"], "Night")
        self.assertIn("Daylight", [segment["phase"] for segment in segments])
        self.assertEqual(segments[-1]["end"], 1440)
        for previous, current in zip(segments, segments[1:]):
            self.assertEqual(previous["end"], current["start"])

    def test_missing_events_still_produce_a_timeline(self):
        segments = timeline_segments({"date": "2026-06-21", "tzid": "UTC"})
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0]["phase"], "Night")
        self.assertEqual(segments[0]["end"], 1440)


if __name__ == "__main__":
    unittest.main()
