//! Keeps RVM's recurrent state on the GPU between frames (CUDA and TensorRT).
//!
//! Without this, ONNX Runtime copies the four state tensors to the host after every
//! frame and back before the next (~3.6 MB each way at 1080p). Here they live in two
//! sets of device buffers that swap roles each frame, and only the RGBA frame crosses
//! the bus.
//!
//! The frame buffers are ordinary host memory. Pinned (page-locked) memory would make the
//! copies faster in theory, but with ORT 1.31 a pinned input makes TensorRT ~8x slower,
//! a pinned output fails outright, and with plain CUDA it gained nothing overall.

use ort::memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType};
use ort::session::{IoBinding, Session};
use ort::value::Tensor;

use super::{STATE_INPUTS, STATE_OUTPUTS};

pub(super) struct CudaIo {
    // Field order matters: the tensors must be dropped before the allocator that made them.
    binding: IoBinding,
    /// `states[cur]` feeds the next run, which writes `states[1 - cur]`.
    states: [Vec<Tensor<f32>>; 2],
    cur: usize,
    rgba_in: Tensor<u8>,
    rgba_out: Tensor<u8>,
    /// The input frame in GPU memory, for frames made there (see `yuv_to_rgba`).
    #[cfg(windows)]
    rgba_gpu: Option<Tensor<u8>>,
    _gpu: Allocator,
}

impl CudaIo {
    pub fn new(session: &Session, (w, h): (u32, u32), state_shapes: &[Vec<i64>]) -> ort::Result<Self> {
        let gpu = Allocator::new(
            session,
            MemoryInfo::new(AllocationDevice::CUDA, 0, AllocatorType::Device, MemoryType::Default)?,
        )?;

        let frame = [1usize, h as usize, w as usize, 4];
        let rgba_in = Tensor::<u8>::new(&Allocator::default(), frame)?;
        let mut rgba_out = Tensor::<u8>::new(&Allocator::default(), frame)?;
        let make_states = || -> ort::Result<Vec<Tensor<f32>>> {
            state_shapes
                .iter()
                .map(|s| Tensor::<f32>::new(&gpu, s.iter().map(|&d| d as usize).collect::<Vec<_>>()))
                .collect()
        };
        let states = [make_states()?, make_states()?];

        let mut binding = session.create_binding()?;
        binding.bind_output("rgba_out", &mut rgba_out)?;
        let mut io = Self {
            binding,
            states,
            cur: 0,
            rgba_in,
            rgba_out,
            #[cfg(windows)]
            rgba_gpu: None,
            _gpu: gpu,
        };
        io.reset()?;
        Ok(io)
    }

    /// Zeroes the state that feeds the next frame.
    pub fn reset(&mut self) -> ort::Result<()> {
        for state in &mut self.states[self.cur] {
            let shape: Vec<usize> = state.shape().iter().map(|&d| d as usize).collect();
            let len = shape.iter().product();
            Tensor::from_array((shape, vec![0.0f32; len]))?.copy_into(&mut *state)?;
        }
        Ok(())
    }

    /// Uploads the frame (binding copies it to the GPU) and binds this frame's inputs and outputs.
    pub fn prepare(&mut self, rgba: &[u8]) -> ort::Result<()> {
        let (_, staging) = self.rgba_in.extract_tensor_mut();
        staging.copy_from_slice(rgba);
        self.binding.bind_input("rgba", &self.rgba_in).map_err(|e| ctx("binding rgba", e))?;
        self.bind_states()
    }

    /// The CUDA address of a GPU buffer for the next input frame, to write it into before
    /// `prepare_gpu`.
    #[cfg(windows)]
    pub fn gpu_input(&mut self) -> ort::Result<*mut std::ffi::c_void> {
        if self.rgba_gpu.is_none() {
            let shape: Vec<usize> = self.rgba_in.shape().iter().map(|&d| d as usize).collect();
            self.rgba_gpu = Some(Tensor::<u8>::new(&self._gpu, shape)?);
        }
        Ok(self.rgba_gpu.as_mut().expect("just made").data_ptr_mut())
    }

    /// Like `prepare`, for the frame written to `gpu_input`.
    #[cfg(windows)]
    pub fn prepare_gpu(&mut self) -> ort::Result<()> {
        let input = self.rgba_gpu.as_ref().ok_or_else(|| ort::Error::new("no GPU input frame"))?;
        self.binding.bind_input("rgba", input).map_err(|e| ctx("binding rgba", e))?;
        self.bind_states()
    }

    fn bind_states(&mut self) -> ort::Result<()> {
        let next = 1 - self.cur;
        for i in 0..STATE_INPUTS.len() {
            self.binding.bind_input(STATE_INPUTS[i], &self.states[self.cur][i]).map_err(|e| ctx(STATE_INPUTS[i], e))?;
            self.binding
                .bind_output(STATE_OUTPUTS[i], &mut self.states[next][i])
                .map_err(|e| ctx(STATE_OUTPUTS[i], e))?;
        }
        Ok(())
    }

    pub fn run(&mut self, session: &mut Session) -> ort::Result<()> {
        drop(session.run_binding(&self.binding).map_err(|e| ctx("run", e))?);
        self.binding.synchronize_outputs().map_err(|e| ctx("sync", e))?;
        self.cur = 1 - self.cur;
        Ok(())
    }

    /// Like `run`, but writes the frame to `out`, CUDA device memory, instead of to the host.
    ///
    /// # Safety
    /// `out` must be valid device memory of at least the output frame's size.
    #[cfg(windows)]
    pub unsafe fn run_into(&mut self, session: &mut Session, out: *mut std::ffi::c_void) -> ort::Result<()> {
        let shape: Vec<i64> = self.rgba_out.shape().to_vec();
        let device = MemoryInfo::new(AllocationDevice::CUDA, 0, AllocatorType::Device, MemoryType::Default)?;
        // SAFETY: the caller promises `out` is big enough; the view lives until the run is done.
        let target = unsafe { ort::value::TensorRefMut::<u8>::from_raw(device, out.cast(), shape.into())? };
        self.binding.bind_output("rgba_out", target).map_err(|e| ctx("binding the shared frame", e))?;
        let result = self.run(session);
        // Back to the host buffer for frames that go through the CPU.
        self.binding.bind_output("rgba_out", &mut self.rgba_out).map_err(|e| ctx("binding rgba_out", e))?;
        result
    }

    pub fn output(&self) -> &[u8] {
        self.rgba_out.extract_tensor().1
    }
}

fn ctx(what: &str, e: ort::Error) -> ort::Error {
    ort::Error::new(format!("{what}: {e}"))
}
