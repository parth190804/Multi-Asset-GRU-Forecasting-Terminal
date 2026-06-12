import os
import logging
from datetime import datetime

def setup_production_tracker():
    """Generates a dynamic runtime monitor log file tracking inputs and system health."""
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    
    log_filename = f"market_terminal_{datetime.now().strftime('%Y-%m')}.log"
    log_filepath = os.path.join(log_dir, log_filename)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - [MONITOR] - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filepath),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger("ProductionMonitor")

if __name__ == "__main__":
    monitor = setup_production_tracker()
    monitor.info("System monitoring metrics successfully initialized. GRU pipeline online.")