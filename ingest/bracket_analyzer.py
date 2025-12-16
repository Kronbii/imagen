"""
Ambient bracket analyzer module.

Analyzes ambient brackets to determine if lights are ON or OFF.
Uses color temperature and daylight white balance metrics.
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
import numpy as np
import rawpy

from ingest.detector import AmbientBracket

logger = logging.getLogger(__name__)

# Daylight white balance is typically 5500-6500K
DAYLIGHT_TEMP_MIN = 5500
DAYLIGHT_TEMP_MAX = 6500
DAYLIGHT_TEMP_TARGET = 6000  # Target for "closest to daylight"


class BracketAnalysis:
    """Analysis results for an ambient bracket."""
    
    def __init__(
        self,
        bracket: AmbientBracket,
        mean_color_temp: float,
        daylight_distance: float,
        lights_state: str,  # "lights_off" or "lights_on"
    ):
        self.bracket = bracket
        self.mean_color_temp = mean_color_temp
        self.daylight_distance = daylight_distance
        self.lights_state = lights_state
    
    def __repr__(self) -> str:
        return (
            f"BracketAnalysis(state={self.lights_state}, "
            f"temp={self.mean_color_temp:.0f}K, "
            f"daylight_dist={self.daylight_distance:.0f}K)"
        )


class BracketAnalyzer:
    """Analyzes ambient brackets to determine lights ON/OFF state."""
    
    def analyze_brackets(
        self, brackets: List[AmbientBracket]
    ) -> List[BracketAnalysis]:
        """
        Analyze all brackets and determine lights ON/OFF state.
        
        Uses color temperature analysis:
        - Lower color temperature = more likely lights OFF (daylight)
        - Closer to daylight WB (5500-6500K) = more likely lights OFF
        
        Args:
            brackets: List of AmbientBracket objects to analyze
            
        Returns:
            List of BracketAnalysis objects, sorted by preference (lights_off first)
        """
        if not brackets:
            return []
        
        analyses = []
        
        for bracket in brackets:
            try:
                analysis = self._analyze_single_bracket(bracket)
                analyses.append(analysis)
            except Exception as e:
                logger.warning(
                    f"Failed to analyze bracket {bracket.raw_paths[0].name}: {e}. "
                    f"Assuming lights_off."
                )
                # Fallback: assume lights_off if analysis fails
                analyses.append(
                    BracketAnalysis(
                        bracket=bracket,
                        mean_color_temp=6000.0,  # Assume daylight
                        daylight_distance=0.0,
                        lights_state="lights_off"
                    )
                )
        
        # Sort by preference: lights_off first, then by daylight_distance (closer = better)
        analyses.sort(
            key=lambda a: (
                0 if a.lights_state == "lights_off" else 1,  # lights_off first
                a.daylight_distance  # Then by distance to daylight
            )
        )
        
        return analyses
    
    def _analyze_single_bracket(self, bracket: AmbientBracket) -> BracketAnalysis:
        """
        Analyze a single bracket to determine lights state.
        
        Uses the LOWEST exposure (EV=-6) frame for analysis.
        At the lowest exposure, only the lights affect the image,
        making it easier to detect if lights are ON or OFF.
        
        Args:
            bracket: AmbientBracket to analyze
            
        Returns:
            BracketAnalysis with lights state determined
        """
        # Find the EV=-6 frame (lowest exposure)
        ev_lowest_idx = None
        for i, ev in enumerate(bracket.ev_values):
            if abs(ev - (-6.0)) < 0.1:  # Close to -6
                ev_lowest_idx = i
                break
        
        if ev_lowest_idx is None:
            # Fallback: find the minimum EV value
            min_ev = min(bracket.ev_values)
            for i, ev in enumerate(bracket.ev_values):
                if abs(ev - min_ev) < 0.1:
                    ev_lowest_idx = i
                    break
        
        if ev_lowest_idx is None:
            # Last resort: use first frame
            ev_lowest_idx = 0
        
        raw_path = bracket.raw_paths[ev_lowest_idx]
        logger.debug(f"Analyzing bracket using lowest exposure frame: {raw_path.name} (EV={bracket.ev_values[ev_lowest_idx]})")
        
        # Load RAW and extract color temperature
        color_temp = self._extract_color_temperature(raw_path)
        
        # Calculate distance to daylight white balance
        if DAYLIGHT_TEMP_MIN <= color_temp <= DAYLIGHT_TEMP_MAX:
            # Within daylight range
            daylight_distance = abs(color_temp - DAYLIGHT_TEMP_TARGET)
        elif color_temp < DAYLIGHT_TEMP_MIN:
            # Below daylight (warmer, likely tungsten lights)
            daylight_distance = DAYLIGHT_TEMP_MIN - color_temp + 1000  # Penalty
        else:
            # Above daylight (cooler, less common)
            daylight_distance = color_temp - DAYLIGHT_TEMP_MAX + 1000  # Penalty
        
        # Determine lights state
        # At lowest exposure (EV=-6), based on actual data:
        # - Lights OFF: 3300-3600K (e.g., 3382K, 3394K, 3411K, 3508K)
        # - Lights ON: 2900-3300K (e.g., 2928K, 3215K, 3225K)
        # 
        # The key insight: lights_off images are WARMER (higher K) than lights_on
        # This is because at EV=-6, lights_off still has some ambient daylight/window light
        # mixed in, while lights_on is pure tungsten which is cooler in color temp.
        # 
        # Use threshold: >= 3300K = lights_off, < 3300K = lights_on
        # With a buffer zone 3250-3350K where we use daylight distance as tiebreaker
        if color_temp >= 3350:
            # Warmer (>=3350K) = lights OFF
            lights_state = "lights_off"
        elif color_temp <= 3250:
            # Cooler (<=3250K) = lights ON (pure tungsten)
            lights_state = "lights_on"
        else:
            # Buffer zone (3250-3350K): use daylight distance as tiebreaker
            # Closer to daylight = lights OFF
            lights_state = "lights_off" if daylight_distance < 2500 else "lights_on"
        
        logger.info(
            f"Bracket analysis for {bracket.raw_paths[0].name}: "
            f"temp={color_temp:.0f}K, daylight_dist={daylight_distance:.0f}K, "
            f"state={lights_state}"
        )
        
        return BracketAnalysis(
            bracket=bracket,
            mean_color_temp=color_temp,
            daylight_distance=daylight_distance,
            lights_state=lights_state
        )
    
    def _extract_color_temperature(self, raw_path: Path) -> float:
        """
        Extract color temperature from RAW file.
        
        Uses rawpy to decode the RAW and estimate color temperature from
        the camera white balance multipliers. Uses a more accurate conversion
        from RGB multipliers to color temperature.
        
        Args:
            raw_path: Path to RAW file
            
        Returns:
            Estimated color temperature in Kelvin
        """
        try:
            with rawpy.imread(str(raw_path)) as raw:
                # Try to get camera white balance
                wb = raw.camera_whitebalance
                
                if wb is not None and len(wb) >= 4:
                    # Convert RGB multipliers to color temperature estimate
                    r, g1, g2, b = wb[:4]
                    
                    # Normalize to green (use average of g1 and g2 if available)
                    g_avg = (g1 + g2) / 2.0 if len(wb) >= 4 else g1
                    if g_avg <= 0:
                        g_avg = 1.0
                    
                    r_norm = r / g_avg
                    b_norm = b / g_avg
                    
                    # Calculate R/B ratio
                    rb_ratio = r_norm / b_norm if b_norm > 0 else 1.0
                    
                    # Improved color temperature estimation from R/B ratio
                    # Based on typical camera WB multipliers:
                    # - Tungsten (3200K): R/B ~ 1.8-2.2
                    # - Daylight (5500K): R/B ~ 1.0-1.1
                    # - Shade (7000K): R/B ~ 0.8-0.9
                    
                    if rb_ratio > 1.6:
                        # Very warm (tungsten lights ON)
                        # R/B > 1.6 typically indicates < 4000K
                        temp = 2800 + (rb_ratio - 1.6) * 600
                    elif rb_ratio > 1.3:
                        # Warm (tungsten influence)
                        # R/B 1.3-1.6: 4000-5000K
                        temp = 4000 + (rb_ratio - 1.3) * 3333
                    elif rb_ratio > 1.0:
                        # Daylight range
                        # R/B 1.0-1.3: 5000-6000K
                        temp = 5000 + (rb_ratio - 1.0) * 3333
                    elif rb_ratio > 0.85:
                        # Cool daylight
                        # R/B 0.85-1.0: 6000-6500K
                        temp = 6000 + (rb_ratio - 0.85) * 3333
                    else:
                        # Very cool (shade/overcast)
                        # R/B < 0.85: > 6500K
                        temp = 6500 + (0.85 - rb_ratio) * 2000
                    
                    # Clamp to reasonable range
                    temp = max(2500, min(10000, temp))
                    
                    logger.debug(
                        f"Color temp for {raw_path.name}: {temp:.0f}K "
                        f"(R={r:.2f}, G={g_avg:.2f}, B={b:.2f}, R/B={rb_ratio:.3f})"
                    )
                    
                    return float(temp)
                
                # Fallback: assume daylight if WB not available
                logger.warning(
                    f"Could not extract color temp from {raw_path.name} (no WB data), "
                    f"assuming daylight (6000K)"
                )
                return 6000.0
                
        except Exception as e:
            logger.warning(
                f"Failed to extract color temp from {raw_path}: {e}. "
                f"Assuming daylight (6000K)"
            )
            return 6000.0

