use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::Semaphore;

pub struct ReadGate {
    armed: AtomicBool,
    pub entered: Semaphore,
    pub resume: Semaphore,
}

impl ReadGate {
    pub fn new() -> Self {
        Self {
            armed: AtomicBool::new(false),
            entered: Semaphore::new(0),
            resume: Semaphore::new(0),
        }
    }

    pub fn arm(&self) {
        self.armed.store(true, Ordering::SeqCst);
    }

    pub async fn pause_if_armed(&self) -> bool {
        if !self.armed.swap(false, Ordering::SeqCst) {
            return false;
        }
        self.entered.add_permits(1);
        self.resume.acquire().await.unwrap().forget();
        true
    }
}
