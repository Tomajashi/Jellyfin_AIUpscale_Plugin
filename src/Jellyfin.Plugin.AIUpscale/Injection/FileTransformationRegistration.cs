using System.Collections;
using System.Reflection;
using System.Runtime.Loader;
using System.Text.Json;
using Jellyfin.Plugin.AIUpscale.Web;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.AIUpscale.Injection;

/// <summary>
/// Hosted startup service that registers web client script injection with the community
/// File Transformation plugin via reflection when installed, avoiding cross-AssemblyLoadContext
/// dependency mismatches on Newtonsoft.Json.
/// </summary>
public sealed class FileTransformationRegistration : IHostedService
{
    private const string TransformationId = "a4b8f190-5d7c-4e21-9c83-7a1d5e3b2f10";

    private readonly ILogger<FileTransformationRegistration> _logger;

    /// <summary>
    /// Initializes a new instance of the <see cref="FileTransformationRegistration"/> class.
    /// </summary>
    public FileTransformationRegistration(ILogger<FileTransformationRegistration> logger)
    {
        _logger = logger;
    }

    /// <summary>
    /// Gets a value indicating whether transformation registration succeeded.
    /// </summary>
    public static bool IsRegistered { get; private set; }

    /// <inheritdoc />
    public Task StartAsync(CancellationToken cancellationToken)
    {
        IsRegistered = TryRegister(_logger);
        return Task.CompletedTask;
    }

    /// <inheritdoc />
    public Task StopAsync(CancellationToken cancellationToken) => Task.CompletedTask;

    /// <summary>
    /// Attempts to register <see cref="IndexHtmlTransformer.TransformIndexHtml"/> with
    /// <c>Jellyfin.Plugin.FileTransformation</c> if present in any loaded assembly context.
    /// </summary>
    public static bool TryRegister(ILogger? logger = null)
    {
        try
        {
            Assembly? ftAssembly = AssemblyLoadContext.All
                .SelectMany(ctx => ctx.Assemblies)
                .FirstOrDefault(a => a.FullName?.Contains("FileTransformation", StringComparison.OrdinalIgnoreCase) == true);

            if (ftAssembly is null)
            {
                logger?.LogInformation(
                    "File Transformation plugin not detected. Real-time upscaling remains available via the native version selector; web OSD injection can be configured manually.");
                return false;
            }

            Type? pluginInterfaceType = ftAssembly.GetType("Jellyfin.Plugin.FileTransformation.PluginInterface");
            MethodInfo? registerMethod = pluginInterfaceType?.GetMethod("RegisterTransformation", BindingFlags.Public | BindingFlags.Static);
            ParameterInfo[]? parameters = registerMethod?.GetParameters();
            if (registerMethod is null || parameters is null || parameters.Length != 1)
            {
                logger?.LogWarning("File Transformation assembly found, but PluginInterface.RegisterTransformation(payload) was not located.");
                return false;
            }

            string payloadJson = JsonSerializer.Serialize(new
            {
                id = Guid.Parse(TransformationId),
                fileNamePattern = @"index\.html$",
                callbackAssembly = typeof(IndexHtmlTransformer).Assembly.FullName,
                callbackClass = typeof(IndexHtmlTransformer).FullName,
                callbackMethod = nameof(IndexHtmlTransformer.TransformIndexHtml)
            });

            object? payloadArg = ConvertPayloadForTargetType(payloadJson, parameters[0].ParameterType);
            if (payloadArg is null)
            {
                logger?.LogWarning(
                    "Unable to construct payload argument of type {Type} for File Transformation plugin.",
                    parameters[0].ParameterType.FullName);
                return false;
            }

            registerMethod.Invoke(null, [payloadArg]);
            logger?.LogInformation("Registered AI Upscale web client injection with File Transformation plugin.");
            return true;
        }
        catch (Exception ex)
        {
            logger?.LogWarning(ex, "Failed to register with File Transformation plugin; falling back to native version selector.");
            return false;
        }
    }

    internal static object? ConvertPayloadForTargetType(string json, Type targetType)
    {
        if (targetType == typeof(string))
        {
            return json;
        }

        // Handle Newtonsoft.Json.Linq.JObject in the target plugin's own AssemblyLoadContext via static Parse(string).
        MethodInfo? parseMethod = targetType.GetMethod("Parse", BindingFlags.Public | BindingFlags.Static, [typeof(string)]);
        if (parseMethod is not null)
        {
            return parseMethod.Invoke(null, [json]);
        }

        return JsonSerializer.Deserialize(json, targetType);
    }
}

/// <summary>
/// Callback target invoked by the File Transformation plugin when serving <c>index.html</c>.
/// </summary>
public static class IndexHtmlTransformer
{
    internal const string ScriptTagMarker = "data-aiupscale-client=\"true\"";
    internal static readonly string ScriptSnippet =
        $"<link rel=\"stylesheet\" href=\"/AIUpscale/Web/aiupscale.css?v={WebAssetProvider.AssetVersionTag}\" data-aiupscale-client=\"true\" />\n" +
        $"<script defer src=\"/AIUpscale/Web/aiupscale.js?v={WebAssetProvider.AssetVersionTag}\" data-aiupscale-client=\"true\"></script>";

    /// <summary>
    /// Callback invoked by Jellyfin.Plugin.FileTransformation with either a PatchRequestPayload,
    /// Newtonsoft JObject, JsonElement, or dictionary containing <c>contents</c>.
    /// </summary>
    public static string TransformIndexHtml(object? payload)
    {
        string contents = ExtractContents(payload);
        return InjectScriptTag(contents);
    }

    /// <summary>
    /// Extracts the <c>contents</c> string from any supported payload representation.
    /// </summary>
    public static string ExtractContents(object? payload)
    {
        if (payload is null)
        {
            return string.Empty;
        }

        if (payload is string raw)
        {
            return raw;
        }

        if (payload is JsonElement element)
        {
            if (element.ValueKind == JsonValueKind.Object)
            {
                foreach (JsonProperty prop in element.EnumerateObject())
                {
                    if (string.Equals(prop.Name, "contents", StringComparison.OrdinalIgnoreCase))
                    {
                        return prop.Value.GetString() ?? string.Empty;
                    }
                }
            }

            return string.Empty;
        }

        if (payload is IDictionary dict)
        {
            foreach (DictionaryEntry entry in dict)
            {
                if (entry.Key is string key && string.Equals(key, "contents", StringComparison.OrdinalIgnoreCase))
                {
                    return entry.Value?.ToString() ?? string.Empty;
                }
            }
        }

        Type type = payload.GetType();

        // Standard POCO property (e.g. PatchRequestPayload.Contents)
        PropertyInfo? contentsProp = type.GetProperty(
            "Contents",
            BindingFlags.Public | BindingFlags.Instance | BindingFlags.IgnoreCase);
        if (contentsProp is not null && contentsProp.GetIndexParameters().Length == 0)
        {
            return contentsProp.GetValue(payload)?.ToString() ?? string.Empty;
        }

        // Newtonsoft JObject / string-indexed map via indexer Item[string]
        PropertyInfo? indexer = type.GetProperty("Item", [typeof(string)]);
        if (indexer is not null)
        {
            object? val = indexer.GetValue(payload, ["contents"]) ?? indexer.GetValue(payload, ["Contents"]);
            if (val is not null)
            {
                return val.ToString() ?? string.Empty;
            }
        }

        return string.Empty;
    }

    /// <summary>
    /// Idempotently inserts the AI Upscale client script tag before the closing body element.
    /// </summary>
    public static string InjectScriptTag(string html)
    {
        if (string.IsNullOrEmpty(html) || html.Contains(ScriptTagMarker, StringComparison.Ordinal))
        {
            return html;
        }

        int closeBodyIdx = html.LastIndexOf("</body>", StringComparison.OrdinalIgnoreCase);
        if (closeBodyIdx < 0)
        {
            return html;
        }

        return html.Insert(closeBodyIdx, $"{ScriptSnippet}\n");
    }
}
