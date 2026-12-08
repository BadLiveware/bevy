use alloc::sync::Arc;
use bevy_app::AppExit;
use bevy_ecs::{
    resource::Resource,
    world::{Mut, World},
};
use std::sync::{Mutex, PoisonError};
use wgpu::ErrorSource;
pub use wgpu_types::error::ErrorType;

use crate::{
    insert_future_resources,
    render_resource::PipelineCache,
    renderer::{wgpu_wrapper, RenderDevice},
    settings::RenderCreation,
    FutureRenderResources, RenderStartup,
};

/// Resource to indicate renderer behavior upon error.
pub enum RenderErrorPolicy {
    /// Pretends nothing happened and continues rendering.
    /// This discards the error after logging it to console.
    /// WARNING: Using this policy could cause hazardous rapid flashing
    /// if the conditions causing the error remain unaddressed, since
    /// rendering will attempt to continue executing.
    /// When choosing to use this policy, be sure to test that the application
    /// remains safe to use.
    Ignore,
    /// Keeps the app alive, but stops rendering further.
    /// This keeps the error state, and will continue polling the [`RenderErrorHandler`]
    /// every frame until some other policy is returned.
    StopRendering,
    /// Attempt renderer recovery with the given [`RenderCreation`].
    Recover(RenderCreation),
}

/// Determines what [`RenderErrorPolicy`] should be used to respond to a given [`RenderError`].
///
/// The handler has access to both the main world and the render world in that order.
/// By the time this is invoked, the error has already been logged. The error is provided
/// for the decision-making reason of how to appropriately respond to it.
///
/// Note that failing to address the source of an error and continuing to render may cause rapid flashing.
/// Be sure to thoroughly test your error handler to ensure you application remains safe
/// to use.
#[derive(Resource)]
pub struct RenderErrorHandler(
    pub for<'a> fn(&'a RenderError, &'a mut World, &'a mut World) -> RenderErrorPolicy,
);

impl RenderErrorHandler {
    fn handle(&self, error: &RenderError, main_world: &mut World, render_world: &mut World) {
        match self.0(error, main_world, render_world) {
            RenderErrorPolicy::Ignore => {
                // Pretend that didn't happen.
                render_world.insert_resource(RenderState::Ready);
            }
            RenderErrorPolicy::StopRendering => {
                // do nothing
            }
            RenderErrorPolicy::Recover(render_creation) => {
                assert!(insert_future_resources(&render_creation, main_world));
                render_world.insert_resource(RenderState::Reinitializing);
            }
        }
    }
}

impl Default for RenderErrorHandler {
    fn default() -> Self {
        // Quit the application for any RenderError. This is overzealous at the moment,
        // but requires more extensive use of the non-fatal error handling pattern in
        // upstream wgpu. RenderErrors are issued when wgpu is used incorrectly.
        // Ignoring a wgpu OutOfMemory or Validation error without addressing the
        // root cause (via hiding or deleting entities or changing rendering settings) will
        // likely hit the same error repeatedly, resulting in hazardous strobing effects.
        // The parameters to this function are (error, main_world, render_world).
        Self(|error, main_world, _| {
            bevy_log::error!("Quitting the application due to {:?} RenderError", error.ty);
            main_world.write_message(AppExit::error());
            RenderErrorPolicy::StopRendering
        })
    }
}

wgpu_wrapper! {
    #[derive(Debug)]
    pub struct WgpuErrorSource(ErrorSource);
}

/// An error encountered during rendering. These are errors reported by wgpu validation layers,
/// and typically indicate problems in the way it is being used.
#[derive(Debug)]
pub struct RenderError {
    pub ty: ErrorType,
    pub description: String,
    pub source: Option<WgpuErrorSource>,
}

/// The current state of the renderer.
#[derive(Resource, Debug)]
pub(crate) enum RenderState {
    /// Just started, [`crate::RenderStartup`] will run in this state.
    Initializing,
    /// Everything is okay and we are rendering stuff every frame.
    Ready,
    /// An error was encountered, and we may decide how to handle it.
    Errored(RenderError),
    /// We are recreating the render context after an error to recover.
    Reinitializing,
}

wgpu_wrapper!(struct WgpuError(wgpu::Error));

/// A function told that the render device is lost: the reason, and wgpu's
/// message.
pub type DeviceLostListener = Arc<dyn Fn(wgpu::DeviceLostReason, &str) + Send + Sync>;

/// Functions called the moment the render device is lost, before the
/// [`RenderErrorHandler`] hears of it (at the next frame's extract).
///
/// For work on the device that wgpu does not see (raw work sent beside
/// it), which must stop, or end, before wgpu frees the memory it tracks:
/// wgpu does that once its own queue is empty after the loss. wgpu calls
/// the listeners from inside the call that lost the device, on that call's
/// thread, and may hold its own locks meanwhile: a listener must not call
/// wgpu, only see to what is its own. Each is called once, in the order
/// added, one at a time, and let go after. A listener added once the device
/// is lost is called at once, on the thread that adds it, unless the
/// listeners are being called (one of them adding it, or another thread):
/// then after them, on the thread calling them.
///
/// In the render world, made anew with each device: the listeners of one
/// device are not carried over to the next.
#[derive(Resource, Clone, Default)]
pub struct DeviceLostListeners(Arc<Mutex<Listening>>);

#[derive(Default)]
struct Listening {
    /// The listeners not yet called.
    listeners: Vec<DeviceLostListener>,
    /// The loss, once there is one.
    lost: Option<(wgpu::DeviceLostReason, String)>,
    /// Whether the listeners are being called.
    calling: bool,
}

impl DeviceLostListeners {
    /// Adds a listener, called after those added before it. Where the
    /// device is already lost, it is called at once; while the listeners
    /// are being called, after them.
    pub fn add(&self, listener: impl Fn(wgpu::DeviceLostReason, &str) + Send + Sync + 'static) {
        let lost = {
            let mut listening = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            listening.listeners.push(Arc::new(listener));
            if listening.lost.is_some() && !listening.calling {
                listening.calling = true;
                listening.lost.clone()
            } else {
                None
            }
        };
        if let Some((reason, message)) = lost {
            self.call_waiting(reason, &message);
        }
    }

    /// Keeps the loss for the listeners added later, and calls those added
    /// so far, unless they are being called already.
    fn call(&self, reason: wgpu::DeviceLostReason, message: &str) {
        let call = {
            let mut listening = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            listening.lost = Some((reason, message.to_owned()));
            !core::mem::replace(&mut listening.calling, true)
        };
        if call {
            self.call_waiting(reason, message);
        }
    }

    /// Calls the listeners not yet called, in the order added, outside the
    /// lock (a listener may add another, called after them), until none is
    /// left, and lets them go. The caller has marked them as being called.
    fn call_waiting(&self, reason: wgpu::DeviceLostReason, message: &str) {
        loop {
            let listeners = {
                let mut listening = self.0.lock().unwrap_or_else(PoisonError::into_inner);
                let listeners = core::mem::take(&mut listening.listeners);
                if listeners.is_empty() {
                    listening.calling = false;
                }
                listeners
            };
            if listeners.is_empty() {
                return;
            }
            for listener in listeners {
                call_listener(listener, reason, message);
            }
        }
    }
}

/// Calls one listener and lets it go: one that panics, in its call, as it
/// is dropped, or both, is logged, and does not keep the others, or the
/// [`RenderErrorHandler`], from hearing of the loss.
fn call_listener(listener: DeviceLostListener, reason: wgpu::DeviceLostReason, message: &str) {
    // (Called by reference, and dropped after, each guarded: a drop that
    // panicked while the call's panic unwound would abort.)
    let called = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        listener(reason, message);
    }));
    if let Err(payload) = called {
        bevy_log::error!("A device-lost listener panicked");
        drop_guarded(payload);
    }
    if !drop_guarded(listener) {
        bevy_log::error!("A device-lost listener panicked as it was let go");
    }
}

/// Drops `value`, catching a panic in its drop (whose own payload is
/// forgotten): whether it dropped without one.
fn drop_guarded<T>(value: T) -> bool {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || drop(value))) {
        Ok(()) => true,
        Err(payload) => {
            core::mem::forget(payload);
            false
        }
    }
}

/// Resource to allow polling wgpu error handlers.
#[derive(Resource)]
pub(crate) struct DeviceErrorHandler {
    device_lost: Arc<Mutex<Option<(wgpu::DeviceLostReason, String)>>>,
    uncaptured: Arc<Mutex<Option<WgpuError>>>,
    listeners: DeviceLostListeners,
}

impl DeviceErrorHandler {
    /// Creates and registers error handlers on the given device and stores them to later be polled.
    pub(crate) fn new(device: &RenderDevice) -> Self {
        let device_lost = Arc::new(Mutex::new(None));
        let uncaptured = Arc::new(Mutex::new(None));
        let listeners = DeviceLostListeners::default();
        {
            // scoped clone to move into closures
            let device_lost = device_lost.clone();
            let uncaptured = uncaptured.clone();
            let listeners = listeners.clone();
            let device = device.wgpu_device();
            // we log errors as soon as they are captured so they stay chronological in logs
            // and only keep the first error, as it often causes other errors downstream
            device.set_device_lost_callback(move |reason, str| {
                bevy_log::error!("Caught DeviceLost error: {reason:?} {str}");
                listeners.call(reason, &str);
                assert!(device_lost.lock().unwrap().replace((reason, str)).is_none());
            });
            device.on_uncaptured_error(Arc::new(move |e| {
                bevy_log::error!("Caught rendering error: {e}");
                uncaptured.lock().unwrap().get_or_insert(WgpuError::new(e));
            }));
        }
        Self {
            device_lost,
            uncaptured,
            listeners,
        }
    }

    /// The listeners told at once when the device is lost.
    pub(crate) fn listeners(&self) -> DeviceLostListeners {
        self.listeners.clone()
    }

    /// Checks to see if any errors have been caught, and returns an appropriate `RenderState`
    pub(crate) fn poll(&self) -> Option<RenderError> {
        // Device lost is more important so we let it take precedence; every error gets logged anyways.
        if let Some((_, description)) = self.device_lost.lock().unwrap().take() {
            return Some(RenderError {
                ty: ErrorType::DeviceLost,
                description,
                source: None,
            });
        }
        if let Some(error) = self.uncaptured.lock().unwrap().take() {
            let (ty, description, source) = match error.into_inner() {
                wgpu::Error::OutOfMemory { source } => {
                    (ErrorType::OutOfMemory, "".to_string(), source)
                }
                wgpu::Error::Validation {
                    source,
                    description,
                } => (ErrorType::Validation, description, source),
                wgpu::Error::Internal {
                    source,
                    description,
                } => (ErrorType::Internal, description, source),
            };
            return Some(RenderError {
                ty,
                description,
                source: Some(WgpuErrorSource::new(source)),
            });
        }
        None
    }
}

/// Updates the state machine that handles the renderer and device lifecycle.
/// Polls the [`DeviceErrorHandler`] and fires the [`RenderErrorHandler`] if needed.
///
/// Runs [`crate::RenderStartup`] after every time a [`RenderDevice`] is acquired.
///
/// We need both the main and render world to properly handle errors, so we wedge ourselves into [extract](bevy_app::SubApp::set_extract).
pub(crate) fn update_state(main_world: &mut World, render_world: &mut World) {
    if let Some(error) = render_world.resource::<DeviceErrorHandler>().poll() {
        render_world.insert_resource(RenderState::Errored(error));
    };

    // Remove the render state so we can provide both worlds to the `RenderErrorHandler`.
    let state = render_world.remove_resource::<RenderState>().unwrap();

    match &state {
        RenderState::Initializing => {
            render_world.run_schedule(RenderStartup);
            render_world.insert_resource(RenderState::Ready);
        }
        RenderState::Ready => {
            // all is well
        }
        RenderState::Errored(error) => {
            main_world.resource_scope(|main_world, error_handler: Mut<RenderErrorHandler>| {
                error_handler.handle(error, main_world, render_world);
            });
        }
        RenderState::Reinitializing => {
            if let Some(render_resources) = main_world
                .get_resource::<FutureRenderResources>()
                .unwrap()
                .clone()
                .lock()
                .unwrap()
                .take()
            {
                let synchronous_pipeline_compilation = render_world
                    .resource::<PipelineCache>()
                    .synchronous_pipeline_compilation;
                render_resources.unpack_into(
                    main_world,
                    render_world,
                    synchronous_pipeline_compilation,
                );
                render_world.insert_resource(RenderState::Initializing);
            }
        }
    }

    // Put the state back if we didn't set a new one
    if render_world.get_resource::<RenderState>().is_none() {
        render_world.insert_resource(state);
    }
}

#[cfg(test)]
mod tests {
    use super::DeviceLostListeners;
    use alloc::sync::Arc;
    use std::sync::Mutex;
    use wgpu::DeviceLostReason;

    #[test]
    fn device_lost_listeners_heard_once_in_order() {
        let listeners = DeviceLostListeners::default();
        let heard = Arc::new(Mutex::new(Vec::new()));
        let note = |name: &'static str| {
            let heard = heard.clone();
            move |_: DeviceLostReason, _: &str| heard.lock().unwrap().push(name)
        };
        let held = Arc::new(());
        {
            let listeners_in = listeners.clone();
            let note_c = note("c");
            let note_a = note("a");
            let held = held.clone();
            listeners.add(move |reason, message| {
                let _ = &held;
                note_a(reason, message);
                // Added while the listeners are being called: after them.
                listeners_in.add(note_c.clone());
            });
        }
        {
            let note_b = note("b");
            listeners.add(move |reason, message| {
                note_b(reason, message);
                panic!("a listener that panics");
            });
        }
        // One that panics as it is let go, and one that panics in its call
        // and again as it is let go.
        struct PanicsOnDrop;
        impl Drop for PanicsOnDrop {
            fn drop(&mut self) {
                panic!("a listener that panics as it is let go");
            }
        }
        {
            let note_d = note("d");
            let panics = PanicsOnDrop;
            listeners.add(move |reason, message| {
                let _ = &panics;
                note_d(reason, message);
            });
        }
        {
            let panics = PanicsOnDrop;
            listeners.add(move |_, _| {
                let _ = &panics;
                panic!("a listener that panics in its call");
            });
        }

        listeners.call(DeviceLostReason::Unknown, "lost");
        assert_eq!(*heard.lock().unwrap(), ["a", "b", "d", "c"]);
        // Let go once called.
        assert_eq!(Arc::strong_count(&held), 1);

        // Added once the device is lost: called at once.
        listeners.add(note("e"));
        assert_eq!(*heard.lock().unwrap(), ["a", "b", "d", "c", "e"]);

        // One added by a listener added late: after it, not inside it.
        {
            let listeners_in = listeners.clone();
            let note_f = note("f");
            let note_f_end = note("f-end");
            let note_g = note("g");
            listeners.add(move |reason, message| {
                note_f(reason, message);
                listeners_in.add(note_g.clone());
                note_f_end(reason, message);
            });
        }
        assert_eq!(
            *heard.lock().unwrap(),
            ["a", "b", "d", "c", "e", "f", "f-end", "g"]
        );
    }
}
