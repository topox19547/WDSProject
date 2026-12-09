"""F1Archive API Client for Formula 1 timing, telemetry, results, and race control data.

API Base: https://f1archive.org/api/v1
Docs: https://f1archive.org/api/docs
"""

from typing import Any, Dict, List, Optional, Union
import pandas as pd
import requests

F1ARCHIVE_BASE = "https://f1archive.org/api/v1"


def _safe_df(data: Any, preferred_key: Optional[str] = None) -> pd.DataFrame:
    """Bulletproof DataFrame conversion that never raises ValueError on unequal list lengths."""
    if data is None:
        return pd.DataFrame()
    if isinstance(data, pd.DataFrame):
        return data

    if isinstance(data, list):
        try:
            return pd.DataFrame(data)
        except Exception:
            try:
                return pd.json_normalize(data)
            except Exception:
                return pd.DataFrame([data])

    if isinstance(data, dict):
        if preferred_key and preferred_key in data and isinstance(data[preferred_key], list):
            try:
                df = pd.DataFrame(data[preferred_key])
                df.attrs["raw"] = data
                return df
            except Exception:
                pass

        candidates = [
            "periods", "events", "messages", "data", "results",
            "laps", "stints", "pit", "weather", "seasons", "drivers", "teams"
        ]
        for key in candidates:
            if key in data and isinstance(data[key], list):
                try:
                    df = pd.DataFrame(data[key])
                    df.attrs["raw"] = data
                    for other in ["periods", "events", "messages"]:
                        if other in data and other != key and isinstance(data[other], list):
                            try:
                                df.attrs[other] = pd.DataFrame(data[other])
                            except Exception:
                                df.attrs[other] = data[other]
                    return df
                except Exception:
                    pass

        try:
            return pd.DataFrame(data)
        except ValueError:
            try:
                df = pd.DataFrame.from_dict(data, orient="index").T
                df.attrs["raw"] = data
                return df
            except Exception:
                pass
        except Exception:
            pass

        try:
            df = pd.DataFrame([data])
            df.attrs["raw"] = data
            return df
        except Exception:
            return pd.DataFrame()

    return pd.DataFrame()


class F1ArchiveClient:
    """Client for querying F1Archive (f1archive.org) data feeds."""

    def __init__(self, base_url: str = F1ARCHIVE_BASE, timeout: int = 30):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def _get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        url = f"{self.base_url}/{path.lstrip('/')}"
        res = self.session.get(url, params=params, timeout=self.timeout)
        res.raise_for_status()
        return res.json()

    # --- Season & Event Metadata ---

    def get_seasons(self) -> pd.DataFrame:
        """Fetch list of all archived seasons, champions, and archive status."""
        data = self._get("/seasons")
        return _safe_df(data, preferred_key="seasons")

    def get_season(self, year: int) -> Dict[str, Any]:
        """Fetch season breakdown: events, sessions, team colors, and standings."""
        return self._get(f"/seasons/{year}")

    def get_events(self, year: int) -> pd.DataFrame:
        """Fetch list of events for a specific season."""
        season = self.get_season(year)
        events = season.get("events", []) if isinstance(season, dict) else season
        return _safe_df(events, preferred_key="events")

    def get_event(self, year: int, event: str) -> Dict[str, Any]:
        """Fetch single event details, sessions, and standings following the event."""
        return self._get(f"/events/{year}/{event}")

    def get_drivers(self) -> pd.DataFrame:
        """Fetch all drivers registered in the archive."""
        data = self._get("/drivers")
        df = _safe_df(data, preferred_key="drivers")
        for col in ["driver_number", "number", "driver"]:
            if col in df.columns:
                df["driver_number"] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
                df["number"] = df["driver_number"]
                break
        return df

    def get_driver(self, driver_id: str) -> Dict[str, Any]:
        """Fetch details for an individual driver by Jolpica/Ergast ID."""
        return self._get(f"/drivers/{driver_id}")

    def get_teams(self) -> pd.DataFrame:
        """Fetch constructor list across seasons."""
        data = self._get("/teams")
        return _safe_df(data, preferred_key="teams")

    # --- Session Feeds ---

    def get_session_results(
        self, year: int, event: str, session: str = "race"
    ) -> pd.DataFrame:
        """Fetch official session classification, grid positions, status/DNFs, and points."""
        data = self._get(f"/sessions/{year}/{event}/{session}/results")
        df = _safe_df(data, preferred_key="results")

        if not df.empty:
            # 1. Guarantee driver_number and number as int64
            num_val = None
            for col in ["driver_number", "number", "driver"]:
                if col in df.columns:
                    num_val = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
                    break
            if num_val is not None:
                df["driver_number"] = num_val
                df["number"] = num_val

            # 2. Guarantee name_acronym / code / full_name
            if "name_acronym" not in df.columns:
                if "code" in df.columns:
                    df["name_acronym"] = df["code"]
                elif "driver_code" in df.columns:
                    df["name_acronym"] = df["driver_code"]
                elif "full_name" in df.columns:
                    df["name_acronym"] = df["full_name"].astype(str).str[:3].str.upper()
                elif "driver_id" in df.columns:
                    df["name_acronym"] = df["driver_id"].astype(str).str[:3].str.upper()

            if "code" not in df.columns and "name_acronym" in df.columns:
                df["code"] = df["name_acronym"]

            if "full_name" not in df.columns:
                if "driver_name" in df.columns:
                    df["full_name"] = df["driver_name"]
                elif "name" in df.columns:
                    df["full_name"] = df["name"]
                elif "name_acronym" in df.columns:
                    df["full_name"] = df["name_acronym"]

            if "team_name" not in df.columns:
                if "constructor_name" in df.columns:
                    df["team_name"] = df["constructor_name"]
                elif "team" in df.columns:
                    df["team_name"] = df["team"]

        return df

    def get_session_laps(
        self,
        year: int,
        event: str,
        session: str = "race",
        driver: Optional[Union[int, str]] = None,
        convert_durations: bool = True,
        filter_race_start_out_lap: bool = True,
    ) -> pd.DataFrame:
        """Fetch lap-by-lap timing, sector splits, speed traps, pit indicators, and tyres.
        
        Args:
            filter_race_start_out_lap: In races, cars leave the pit lane 40m before the race
                to reach the starting grid. When True, is_pit_out_lap on Lap 1 is set to False
                so that standing starts are not counted as pit stops.
        """
        params = {"driver": str(driver)} if driver is not None else None
        data = self._get(f"/sessions/{year}/{event}/{session}/laps", params=params)
        df = _safe_df(data, preferred_key="laps")

        if not df.empty:
            # 1. Guarantee driver_number and number as int64
            num_val = None
            for col in ["driver_number", "number", "driver"]:
                if col in df.columns:
                    num_val = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
                    break
            if num_val is not None:
                df["driver_number"] = num_val
                df["number"] = num_val

            # 2. Guarantee BOTH lap_number AND lap as int64
            lap_val = None
            for col in ["lap_number", "lap"]:
                if col in df.columns:
                    lap_val = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
                    break
            if lap_val is not None:
                df["lap_number"] = lap_val
                df["lap"] = lap_val

            # 3. Convert duration columns to seconds (float)
            if convert_durations:
                for col in [c for c in df.columns if c.endswith("_ns")]:
                    sec_col = col[:-3]
                    if sec_col not in df.columns:
                        df[sec_col] = df[col] / 1e9

                # Guarantee lap_duration exists
                for dur_col in ["lap_time", "lap_duration_ns", "lap_time_ns", "duration"]:
                    if dur_col in df.columns and "lap_duration" not in df.columns:
                        if dur_col.endswith("_ns"):
                            df["lap_duration"] = df[dur_col] / 1e9
                        else:
                            df["lap_duration"] = pd.to_numeric(df[dur_col], errors="coerce")
                        break

            # 4. Guarantee pit indicators
            if "pit_out" in df.columns:
                raw_pit_out = df["pit_out"].notna() & (df["pit_out"] != False) & (df["pit_out"] != 0)
            else:
                raw_pit_out = pd.Series(False, index=df.index)

            # In race sessions, filter out pre-race reconnaissance to the grid on Lap 1
            is_race = str(session).lower() in ["race", "sprint"]
            if is_race and filter_race_start_out_lap and "lap_number" in df.columns:
                df["is_pit_out_lap"] = raw_pit_out & (df["lap_number"] > 1)
            else:
                df["is_pit_out_lap"] = raw_pit_out

            if "pit_in" in df.columns:
                raw_pit_in = df["pit_in"].notna() & (df["pit_in"] != False) & (df["pit_in"] != 0)
            else:
                raw_pit_in = pd.Series(False, index=df.index)

            if is_race and filter_race_start_out_lap and "lap_number" in df.columns:
                df["is_pit_in_lap"] = raw_pit_in & (df["lap_number"] > 1)
            else:
                df["is_pit_in_lap"] = raw_pit_in

            # 5. Guarantee compound column exists
            if "compound" not in df.columns:
                df["compound"] = "UNKNOWN"

        return df

    def get_timeline(
        self,
        year: int,
        event: str,
        session: str = "race",
        key: str = "periods",
    ) -> pd.DataFrame:
        """Fetch unified track status periods and session events."""
        data = self._get(f"/sessions/{year}/{event}/{session}/timeline")
        return _safe_df(data, preferred_key=key)

    def get_timeline_events(
        self, year: int, event: str, session: str = "race"
    ) -> pd.DataFrame:
        """Fetch the individual session events list from the timeline feed."""
        return self.get_timeline(year, event, session, key="events")

    def get_race_control(
        self, year: int, event: str, session: str = "race"
    ) -> pd.DataFrame:
        """Fetch official race control messages, flags, and steward investigations."""
        data = self._get(f"/sessions/{year}/{event}/{session}/race-control")
        return _safe_df(data, preferred_key="messages")

    def get_weather(
        self, year: int, event: str, session: str = "race"
    ) -> pd.DataFrame:
        """Fetch track and ambient weather conditions across the session."""
        data = self._get(f"/sessions/{year}/{event}/{session}/weather")
        return _safe_df(data, preferred_key="weather")

    def get_pit_stops(
        self, year: int, event: str, session: str = "race"
    ) -> pd.DataFrame:
        """Fetch pit stop entries for the session."""
        data = self._get(f"/sessions/{year}/{event}/{session}/pit-stops")
        return _safe_df(data, preferred_key="pit_stops")

    def get_stints(
        self, year: int, event: str, session: str = "race"
    ) -> pd.DataFrame:
        """Fetch tyre stint summaries for the session."""
        data = self._get(f"/sessions/{year}/{event}/{session}/stints")
        return _safe_df(data, preferred_key="stints")

    def get_track(
        self, year: int, event: str, session: str = "race"
    ) -> Dict[str, Any]:
        """Fetch circuit geometry coordinates, layout outlines, and corner positions."""
        return self._get(f"/sessions/{year}/{event}/{session}/track")

    # --- Telemetry Feeds ---

    def get_telemetry(
        self,
        year: int,
        event: str,
        session: str,
        drivers: List[Union[int, str]],
        from_ns: Optional[int] = None,
        to_ns: Optional[int] = None,
        channels: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Query car telemetry for up to 6 drivers over a window up to 15 minutes."""
        params: Dict[str, Any] = {
            "drivers": ",".join(str(d) for d in drivers)
        }
        if from_ns is not None:
            params["from_ns"] = from_ns
        if to_ns is not None:
            params["to_ns"] = to_ns
        if channels:
            params["channels"] = ",".join(channels)

        return self._get(f"/sessions/{year}/{event}/{session}/telemetry", params=params)

    def get_lap_telemetry(
        self,
        year: int,
        event: str,
        session: str,
        driver: Union[int, str],
        lap: int,
    ) -> Dict[str, Any]:
        """Fetch all high-frequency telemetry samples mapped within a single lap."""
        return self._get(f"/sessions/{year}/{event}/{session}/laps/{driver}/{lap}/telemetry")
