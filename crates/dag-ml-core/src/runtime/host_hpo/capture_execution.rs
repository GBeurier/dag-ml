impl SequentialScheduler {
    /// Capture-gated serial search, durable or not. It writes one evidence
    /// stream to `sink`; a returned status finishes it with a real completion,
    /// and a propagated failure terminalizes pending owned attempts and returns
    /// a typed abort with no completion.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_captured_host_hpo_search(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        provider: &dyn RuntimeDataProvider,
        provider_factory: Option<&dyn HostHpoCandidateProviderFactory>,
        controller_factory: Option<&dyn HostHpoCandidateControllerFactory>,
        request: &HostHpoCaptureSearchRequest,
        source: &mut dyn HostHpoCaptureProposalSource,
        sink: Box<dyn std::io::Write + '_>,
        durable: Option<(
            &HostHpoCaptureResumeOptions,
            &mut dyn HostHpoCaptureProgress,
        )>,
    ) -> Result<HostHpoCaptureOutcome> {
        let (options, progress) = durable.unzip();
        let session = HostHpoCaptureSession::open(plan, request, options, &mut *source, sink)?;
        session.run(options, source, progress, |proposals, durable| {
            self.execute_host_hpo_search_inner(
                plan,
                controllers,
                provider,
                provider_factory,
                controller_factory,
                &request.request,
                proposals,
                durable,
            )
        })
    }

    /// Capture-gated parallel windows. Asks and owner transitions stay on the
    /// coordinator thread, so the session never crosses into a worker.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_captured_parallel_host_hpo_search(
        &self,
        plan: &ExecutionPlan,
        provider_factory: &dyn HostHpoCandidateProviderFactory,
        controller_factory: &dyn HostHpoCandidateControllerFactory,
        request: &HostHpoCaptureSearchRequest,
        source: &mut dyn HostHpoCaptureProposalSource,
        sink: Box<dyn std::io::Write + '_>,
        max_parallel_trials: usize,
        durable: Option<(
            &HostHpoCaptureResumeOptions,
            &mut dyn HostHpoCaptureProgress,
        )>,
    ) -> Result<HostHpoCaptureOutcome> {
        let (options, progress) = durable.unzip();
        let session = HostHpoCaptureSession::open(plan, request, options, &mut *source, sink)?;
        session.run(options, source, progress, |proposals, durable| {
            self.execute_parallel_host_hpo_search_inner(
                plan,
                provider_factory,
                controller_factory,
                &request.request,
                proposals,
                max_parallel_trials,
                durable,
            )
        })
    }
}
