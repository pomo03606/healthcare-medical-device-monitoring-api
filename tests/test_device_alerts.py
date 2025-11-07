import pytest
import asyncio
from unittest.mock import Mock, AsyncMock, patch
from src.monitors.device_monitor import DeviceMonitor
from src.alerts.alert_manager import AlertManager
from src.data.device_data import DeviceDataProcessor
import json


class TestDeviceAlerts:
    """Test suite for medical device alert functionality"""
    
    @pytest.fixture
    def mock_device_data(self):
        """Fixture providing mock device data for testing"""
        return {
            "device_id": "MONITOR_001",
            "device_type": "vital_signs",
            "timestamp": "2025-01-15T10:30:00Z",
            "patient_id": "PAT_12345",
            "readings": {
                "heart_rate": 85,
                "blood_pressure": {"systolic": 120, "diastolic": 80},
                "oxygen_saturation": 98,
                "temperature": 98.6,
                "respiratory_rate": 16
            },
            "status": "active"
        }
    
    @pytest.fixture
    def alert_manager(self):
        """Fixture providing AlertManager instance"""
        return AlertManager()
    
    @pytest.fixture
    def device_monitor(self, alert_manager):
        """Fixture providing DeviceMonitor instance with mocked dependencies"""
        monitor = DeviceMonitor(alert_manager)
        monitor.data_processor = Mock(spec=DeviceDataProcessor)
        return monitor
    
    @pytest.mark.asyncio
    async def test_critical_heart_rate_alert(self, device_monitor, mock_device_data):
        """Test critical heart rate generates immediate alert"""
        # Given - Critical heart rate data
        mock_device_data["readings"]["heart_rate"] = 180  # Critical high
        
        with patch.object(device_monitor.alert_manager, 'trigger_alert') as mock_trigger:
            # When
            await device_monitor.process_device_reading(mock_device_data)
            
            # Then
            mock_trigger.assert_called_once()
            alert_call = mock_trigger.call_args[1]
            assert alert_call["severity"] == "CRITICAL"
            assert alert_call["alert_type"] == "VITAL_SIGN_ABNORMAL"
            assert "heart_rate" in alert_call["message"]
            assert alert_call["patient_id"] == "PAT_12345"
    
    @pytest.mark.asyncio
    async def test_low_oxygen_saturation_alert(self, device_monitor, mock_device_data):
        """Test low oxygen saturation triggers urgent alert"""
        # Given - Low oxygen saturation
        mock_device_data["readings"]["oxygen_saturation"] = 88  # Below normal threshold
        
        with patch.object(device_monitor.alert_manager, 'trigger_alert') as mock_trigger:
            # When
            await device_monitor.process_device_reading(mock_device_data)
            
            # Then
            mock_trigger.assert_called_once()
            alert_call = mock_trigger.call_args[1]
            assert alert_call["severity"] == "URGENT"
            assert "oxygen_saturation" in alert_call["message"]
            assert alert_call["readings"]["oxygen_saturation"] == 88
    
    @pytest.mark.asyncio
    async def test_device_disconnection_alert(self, device_monitor):
        """Test device disconnection triggers connectivity alert"""
        # Given - Device disconnection event
        disconnection_event = {
            "device_id": "MONITOR_002",
            "device_type": "cardiac_monitor", 
            "event_type": "DISCONNECTED",
            "timestamp": "2025-01-15T10:35:00Z",
            "patient_id": "PAT_67890",
            "last_reading": "2025-01-15T10:30:00Z"
        }
        
        with patch.object(device_monitor.alert_manager, 'trigger_alert') as mock_trigger:
            # When
            await device_monitor.handle_device_event(disconnection_event)
            
            # Then
            mock_trigger.assert_called_once()
            alert_call = mock_trigger.call_args[1]
            assert alert_call["severity"] == "HIGH"
            assert alert_call["alert_type"] == "DEVICE_DISCONNECTED"
            assert alert_call["device_id"] == "MONITOR_002"
    
    @pytest.mark.asyncio
    async def test_multiple_abnormal_readings_escalation(self, device_monitor, mock_device_data):
        """Test multiple consecutive abnormal readings escalate alert severity"""
        # Given - Multiple abnormal readings
        abnormal_readings = [
            {**mock_device_data, "readings": {**mock_device_data["readings"], "heart_rate": 150}},
            {**mock_device_data, "readings": {**mock_device_data["readings"], "heart_rate": 155}},
            {**mock_device_data, "readings": {**mock_device_data["readings"], "heart_rate": 160}}
        ]
        
        with patch.object(device_monitor.alert_manager, 'trigger_alert') as mock_trigger:
            # When - Process multiple readings
            for reading in abnormal_readings:
                await device_monitor.process_device_reading(reading)
            
            # Then - Should escalate severity after multiple alerts
            assert mock_trigger.call_count == 3
            # Last alert should have escalated severity
            final_alert = mock_trigger.call_args_list[-1][1]
            assert final_alert["severity"] in ["CRITICAL", "HIGH"]
    
    @pytest.mark.asyncio
    async def test_blood_pressure_threshold_alerts(self, device_monitor, mock_device_data):
        """Test blood pressure threshold monitoring and alerts"""
        # Given - Hypertensive crisis readings
        mock_device_data["readings"]["blood_pressure"] = {
            "systolic": 200,  # Hypertensive crisis
            "diastolic": 120
        }
        
        with patch.object(device_monitor.alert_manager, 'trigger_alert') as mock_trigger:
            # When
            await device_monitor.process_device_reading(mock_device_data)
            
            # Then
            mock_trigger.assert_called_once()
            alert_call = mock_trigger.call_args[1]
            assert alert_call["severity"] == "CRITICAL"
            assert "blood_pressure" in alert_call["message"]
            assert alert_call["readings"]["blood_pressure"]["systolic"] == 200
    
    @pytest.mark.asyncio
    async def test_temperature_alert_thresholds(self, device_monitor, mock_device_data):
        """Test temperature monitoring for fever and hypothermia"""
        test_cases = [
            (104.5, "CRITICAL", "hyperthermia"),  # Dangerous fever
            (95.0, "URGENT", "hypothermia"),     # Dangerous low temp
            (101.5, "MEDIUM", "fever")           # Moderate fever
        ]
        
        for temp, expected_severity, condition in test_cases:
            mock_device_data["readings"]["temperature"] = temp
            
            with patch.object(device_monitor.alert_manager, 'trigger_alert') as mock_trigger:
                # When
                await device_monitor.process_device_reading(mock_device_data)
                
                # Then
                mock_trigger.assert_called_once()
                alert_call = mock_trigger.call_args[1]
                assert alert_call["severity"] == expected_severity
                assert condition in alert_call["message"].lower() or "temperature" in alert_call["message"]
    
    @pytest.mark.asyncio
    async def test_alert_suppression_for_normal_readings(self, device_monitor, mock_device_data):
        """Test that normal readings don't trigger unnecessary alerts"""
        # Given - Normal vital signs (using fixture defaults)
        # mock_device_data already contains normal readings
        
        with patch.object(device_monitor.alert_manager, 'trigger_alert') as mock_trigger:
            # When
            await device_monitor.process_device_reading(mock_device_data)
            
            # Then - No alerts should be triggered for normal readings
            mock_trigger.assert_not_called()
    
    @pytest.mark.asyncio
    async def test_alert_notification_delivery(self, alert_manager):
        """Test alert notification is properly formatted and delivered"""
        # Given
        alert_data = {
            "severity": "CRITICAL",
            "alert_type": "VITAL_SIGN_ABNORMAL",
            "patient_id": "PAT_12345",
            "device_id": "MONITOR_001",
            "message": "Critical heart rate: 180 bpm",
            "timestamp": "2025-01-15T10:30:00Z",
            "readings": {"heart_rate": 180}
        }
        
        with patch.object(alert_manager, 'send_notification') as mock_send:
            # When
            await alert_manager.trigger_alert(**alert_data)
            
            # Then
            mock_send.assert_called_once()
            notification = mock_send.call_args[0][0]
            assert notification["severity"] == "CRITICAL"
            assert notification["patient_id"] == "PAT_12345"
            assert "180 bpm" in notification["message"]
    
    @pytest.mark.asyncio
    async def test_alert_acknowledgment_workflow(self, alert_manager):
        """Test alert acknowledgment and resolution workflow"""
        # Given - Create and trigger an alert
        alert_id = "ALERT_001"
        
        with patch.object(alert_manager, 'get_alert_status') as mock_status:
            mock_status.return_value = "ACTIVE"
            
            # When - Acknowledge the alert
            result = await alert_manager.acknowledge_alert(alert_id, "NURSE_001", "Attending to patient")
            
            # Then
            assert result["status"] == "ACKNOWLEDGED"
            assert result["acknowledged_by"] == "NURSE_001"
            assert result["acknowledgment_note"] == "Attending to patient"