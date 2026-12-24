const AIUpscaleConfig = {
  pluginUniqueId: 'e9d4f2a8-6b3c-4f91-9e5a-2c8d1f7b4a03',
};

export default function (view) {
  function loadConfig() {
    Dashboard.showLoadingMsg();
    ApiClient.getPluginConfiguration(AIUpscaleConfig.pluginUniqueId).then((config) => {
      view.querySelector('#WorkerUrl').value = config.WorkerUrl || 'http://aiupscale-worker:7865';
      view.querySelector('#WorkerApiKey').value = config.WorkerApiKey || '';
      view.querySelector('#RealtimeEnabled').checked = config.RealtimeEnabled !== false;
      view.querySelector('#DefaultTargetHeight').value = config.DefaultTargetHeight || 1080;
      view.querySelector('#NamingTemplate').value = config.NamingTemplate || '{name} - AI {height}p';
      Dashboard.hideLoadingMsg();
    });
  }

  function testWorker() {
    const banner = view.querySelector('#WorkerStatusBanner');
    banner.textContent = 'Checking worker...';
    ApiClient.getJSON(ApiClient.getUrl('AIUpscale/Status'))
      .then((status) => {
        if (status.WorkerReachable) {
          banner.textContent = `Worker reachable (${status.WorkerTier || 'unknown'} tier, version ${status.WorkerVersion || 'unknown'}).`;
        } else {
          banner.textContent = `Worker unreachable: ${status.WorkerError || 'connection failed'}`;
        }
      })
      .catch((err) => {
        banner.textContent = `Failed to query plugin status: ${err}`;
      });
  }

  view.addEventListener('viewshow', loadConfig);
  view.querySelector('#TestWorkerBtn').addEventListener('click', testWorker);

  view.querySelector('#AIUpscaleConfigForm').addEventListener('submit', (e) => {
    e.preventDefault();
    Dashboard.showLoadingMsg();
    ApiClient.getPluginConfiguration(AIUpscaleConfig.pluginUniqueId).then((config) => {
      config.WorkerUrl = view.querySelector('#WorkerUrl').value.trim();
      config.WorkerApiKey = view.querySelector('#WorkerApiKey').value;
      config.RealtimeEnabled = view.querySelector('#RealtimeEnabled').checked;
      config.DefaultTargetHeight = parseInt(view.querySelector('#DefaultTargetHeight').value, 10) || 1080;
      config.NamingTemplate = view.querySelector('#NamingTemplate').value.trim() || '{name} - AI {height}p';

      ApiClient.updatePluginConfiguration(AIUpscaleConfig.pluginUniqueId, config).then((result) => {
        Dashboard.processPluginConfigurationUpdateResult(result);
      });
    });
  });
}
