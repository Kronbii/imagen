"""
EXIF reader module for extracting metadata from RAW and JPG files.

Uses exifread for embedded EXIF data (no XMP sidecars).
"""

from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any
import logging
import exifread

logger = logging.getLogger(__name__)


class RawExifData:
    """Container for RAW file EXIF data."""
    
    def __init__(
        self,
        datetime_original: datetime,
        exposure_compensation: Optional[float],
        iso: Optional[int],
        shutter_speed_value: Optional[float],
        aperture_value: Optional[float],
        white_balance_kelvin: Optional[int],
        white_balance_tint: Optional[int],
        flash: Optional[bool],
        wb_debug: Optional[Dict[str, str]] = None,
        shutter_raw_tag: Optional[str] = None,
        aperture_raw_tag: Optional[str] = None,
    ):
        self.datetime_original = datetime_original
        self.exposure_compensation = exposure_compensation
        self.iso = iso
        self.shutter_speed_value = shutter_speed_value
        self.aperture_value = aperture_value
        # White balance fields are "best effort" - may not be reliable
        # For Sony cameras, WB info is often in MakerNotes (not accessible via exifread)
        self.white_balance_kelvin = white_balance_kelvin
        self.white_balance_tint = white_balance_tint
        self.flash = flash
        # Raw WB tag strings for debugging/inspection
        self.wb_debug = wb_debug or {}
        # Raw tag strings for shutter and aperture (which tag was used)
        self.shutter_raw_tag = shutter_raw_tag
        self.aperture_raw_tag = aperture_raw_tag
    
    def __repr__(self) -> str:
        return (
            f"RawExifData(datetime={self.datetime_original}, "
            f"EV={self.exposure_compensation}, ISO={self.iso}, "
            f"shutter={self.shutter_speed_value}, aperture={self.aperture_value})"
        )


class JpgExifData:
    """Container for JPG file EXIF data."""
    
    def __init__(self, datetime_original: datetime):
        self.datetime_original = datetime_original
    
    def __repr__(self) -> str:
        return f"JpgExifData(datetime={self.datetime_original})"


class ExifReader:
    """Reads EXIF data from image files."""
    
    @staticmethod
    def read_raw_exif(file_path: Path) -> Optional[RawExifData]:
        """
        Read EXIF data from RAW file.
        
        Args:
            file_path: Path to RAW file
            
        Returns:
            RawExifData if successful, None if DateTimeOriginal is missing
            
        Raises:
            IOError: If file cannot be read
        """
        try:
            with open(file_path, "rb") as f:
                tags = exifread.process_file(f, details=False)
        except Exception as e:
            logger.error(f"Failed to read EXIF from {file_path}: {e}")
            raise IOError(f"Cannot read EXIF from {file_path}: {e}")
        
        # DateTimeOriginal is required
        if "EXIF DateTimeOriginal" not in tags:
            logger.warning(f"Missing DateTimeOriginal in {file_path}")
            return None
        
        # Parse DateTimeOriginal
        datetime_str = str(tags["EXIF DateTimeOriginal"])
        try:
            datetime_original = datetime.strptime(datetime_str, "%Y:%m:%d %H:%M:%S")
        except ValueError:
            logger.warning(f"Invalid DateTimeOriginal format in {file_path}: {datetime_str}")
            return None
        
        # Parse optional fields with fallbacks
        # EV: try ExposureCompensation first, fallback to ExposureBiasValue
        exposure_compensation = ExifReader._parse_rational(
            tags.get("EXIF ExposureCompensation")
        )
        if exposure_compensation is None:
            exposure_compensation = ExifReader._parse_rational(
                tags.get("EXIF ExposureBiasValue")
            )
        
        iso = ExifReader._parse_int(tags.get("EXIF ISOSpeedRatings"))
        
        # Shutter: try ShutterSpeedValue first, fallback to ExposureTime
        shutter_tag = tags.get("EXIF ShutterSpeedValue")
        shutter_speed_value = ExifReader._parse_rational(shutter_tag)
        shutter_raw_tag = None
        if shutter_tag is not None:
            shutter_raw_tag = f"EXIF ShutterSpeedValue: {str(shutter_tag)}"
        else:
            exposure_time_tag = tags.get("EXIF ExposureTime")
            shutter_speed_value = ExifReader._parse_rational(exposure_time_tag)
            if exposure_time_tag is not None:
                shutter_raw_tag = f"EXIF ExposureTime: {str(exposure_time_tag)}"
        
        # Aperture: try ApertureValue first, fallback to FNumber
        aperture_tag = tags.get("EXIF ApertureValue")
        aperture_value = ExifReader._parse_rational(aperture_tag)
        aperture_raw_tag = None
        if aperture_tag is not None:
            aperture_raw_tag = f"EXIF ApertureValue: {str(aperture_tag)}"
        else:
            fnumber_tag = tags.get("EXIF FNumber")
            aperture_value = ExifReader._parse_rational(fnumber_tag)
            if fnumber_tag is not None:
                aperture_raw_tag = f"EXIF FNumber: {str(fnumber_tag)}"
        
        # WhiteBalance (optional, best effort)
        # Note: EXIF WhiteBalance is typically Auto/Manual flag, not Kelvin
        # For Sony cameras, Kelvin/tint often lives in MakerNotes (not accessible via exifread)
        white_balance_tag = tags.get("EXIF WhiteBalance")
        white_balance_kelvin = None  # Don't try to parse as Kelvin - it's usually a flag
        white_balance_tint_tag = tags.get("EXIF WhiteBalanceTint")
        white_balance_tint = ExifReader._parse_rational(white_balance_tint_tag)
        
        # Collect raw WB tag strings for debugging
        wb_debug = {}
        if white_balance_tag is not None:
            wb_debug["EXIF WhiteBalance"] = str(white_balance_tag)
        if white_balance_tint_tag is not None:
            wb_debug["EXIF WhiteBalanceTint"] = str(white_balance_tint_tag)
        # Check for any other WB-related tags
        for tag_name in tags.keys():
            if "white" in tag_name.lower() or "wb" in tag_name.lower() or "color" in tag_name.lower():
                if tag_name not in wb_debug:
                    wb_debug[tag_name] = str(tags[tag_name])
        
        # Flash flag (optional)
        flash = ExifReader._parse_flash_flag(tags.get("EXIF Flash"))
        
        return RawExifData(
            datetime_original=datetime_original,
            exposure_compensation=exposure_compensation,
            iso=iso,
            shutter_speed_value=shutter_speed_value,
            aperture_value=aperture_value,
            white_balance_kelvin=white_balance_kelvin,
            white_balance_tint=white_balance_tint,
            flash=flash,
            wb_debug=wb_debug if wb_debug else None,
            shutter_raw_tag=shutter_raw_tag,
            aperture_raw_tag=aperture_raw_tag,
        )
    
    @staticmethod
    def read_jpg_exif(file_path: Path) -> Optional[JpgExifData]:
        """
        Read EXIF data from JPG file.
        
        Args:
            file_path: Path to JPG file
            
        Returns:
            JpgExifData if successful, None if DateTimeOriginal is missing
            
        Raises:
            IOError: If file cannot be read
        """
        try:
            with open(file_path, "rb") as f:
                tags = exifread.process_file(f, details=False)
        except Exception as e:
            logger.error(f"Failed to read EXIF from {file_path}: {e}")
            raise IOError(f"Cannot read EXIF from {file_path}: {e}")
        
        # DateTimeOriginal is required
        if "EXIF DateTimeOriginal" not in tags:
            logger.warning(f"Missing DateTimeOriginal in {file_path}")
            return None
        
        # Parse DateTimeOriginal
        datetime_str = str(tags["EXIF DateTimeOriginal"])
        try:
            datetime_original = datetime.strptime(datetime_str, "%Y:%m:%d %H:%M:%S")
        except ValueError:
            logger.warning(f"Invalid DateTimeOriginal format in {file_path}: {datetime_str}")
            return None
        
        return JpgExifData(datetime_original=datetime_original)
    
    @staticmethod
    def _parse_rational(tag) -> Optional[float]:
        """Parse EXIF rational value to float."""
        if tag is None:
            return None
        try:
            # exifread returns Fraction objects for rationals
            return float(tag.values[0])
        except (ValueError, AttributeError, IndexError):
            return None
    
    @staticmethod
    def _parse_int(tag) -> Optional[int]:
        """Parse EXIF integer value."""
        if tag is None:
            return None
        try:
            return int(str(tag.values[0]))
        except (ValueError, AttributeError, IndexError):
            return None
    
    @staticmethod
    def _parse_flash_flag(tag) -> Optional[bool]:
        """Parse EXIF flash flag."""
        if tag is None:
            return None
        try:
            # Flash is a bitmask, bit 0 indicates flash fired
            flash_value = int(str(tag.values[0]))
            return bool(flash_value & 0x1)
        except (ValueError, AttributeError, IndexError):
            return None

