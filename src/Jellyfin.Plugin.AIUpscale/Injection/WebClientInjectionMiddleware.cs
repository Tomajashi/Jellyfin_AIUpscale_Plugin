using System.Text;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.AIUpscale.Injection;

/// <summary>
/// Registers <see cref="WebClientInjectionMiddleware"/> into Jellyfin's ASP.NET Core HTTP pipeline
/// so <c>aiupscale.js</c> and <c>aiupscale.css</c> load automatically in Jellyfin Web and
/// Jellyfin Media Player without requiring external File Transformation or JavaScript Injector plugins.
/// </summary>
public sealed class WebClientInjectionStartupFilter : IStartupFilter
{
    /// <summary>
    /// Gets a value indicating whether the built-in ASP.NET Core injection middleware was registered.
    /// </summary>
    public static bool IsActive { get; internal set; }

    /// <inheritdoc />
    public Action<IApplicationBuilder> Configure(Action<IApplicationBuilder> next)
    {
        IsActive = true;
        return app =>
        {
            app.UseMiddleware<WebClientInjectionMiddleware>();
            next(app);
        };
    }
}

/// <summary>
/// Non-destructive in-memory HTML middleware that idempotently injects the AI Upscale client
/// stylesheet and script into Jellyfin's <c>index.html</c> responses.
/// </summary>
public sealed class WebClientInjectionMiddleware
{
    private readonly RequestDelegate _next;
    private readonly ILogger<WebClientInjectionMiddleware> _logger;

    /// <summary>
    /// Initializes a new instance of the <see cref="WebClientInjectionMiddleware"/> class.
    /// </summary>
    public WebClientInjectionMiddleware(RequestDelegate next, ILogger<WebClientInjectionMiddleware> logger)
    {
        _next = next;
        _logger = logger;
    }

    /// <summary>
    /// Returns <c>true</c> if the request path targets Jellyfin Web's <c>index.html</c> entry page.
    /// </summary>
    public static bool IsIndexHtmlPath(PathString path)
    {
        string value = path.Value ?? string.Empty;
        if (string.IsNullOrEmpty(value))
        {
            return false;
        }

        return value.EndsWith("/web/index.html", StringComparison.OrdinalIgnoreCase)
            || value.Equals("/index.html", StringComparison.OrdinalIgnoreCase)
            || value.Equals("/web", StringComparison.OrdinalIgnoreCase)
            || value.Equals("/web/", StringComparison.OrdinalIgnoreCase)
            || value.EndsWith("/web/", StringComparison.OrdinalIgnoreCase);
    }

    /// <inheritdoc />
    public async Task InvokeAsync(HttpContext context)
    {
        if (!HttpMethods.IsGet(context.Request.Method) || !IsIndexHtmlPath(context.Request.Path))
        {
            await _next(context).ConfigureAwait(false);
            return;
        }

        // Request uncompressed fresh HTML for this tiny (~2 KB) entry document so injection is reliable.
        context.Request.Headers.Remove("Accept-Encoding");
        context.Request.Headers.Remove("If-None-Match");
        context.Request.Headers.Remove("If-Modified-Since");

        Stream originalBody = context.Response.Body;
        using var buffer = new MemoryStream();
        context.Response.Body = buffer;

        try
        {
            await _next(context).ConfigureAwait(false);

            buffer.Position = 0;
            bool isHtml = context.Response.StatusCode == StatusCodes.Status200OK
                && (context.Response.ContentType?.Contains("text/html", StringComparison.OrdinalIgnoreCase) == true);

            if (!isHtml)
            {
                await buffer.CopyToAsync(originalBody, context.RequestAborted).ConfigureAwait(false);
                return;
            }

            string html = await new StreamReader(buffer, Encoding.UTF8, detectEncodingFromByteOrderMarks: true, leaveOpen: true)
                .ReadToEndAsync(context.RequestAborted)
                .ConfigureAwait(false);

            string injected = IndexHtmlTransformer.InjectScriptTag(html);
            byte[] outBytes = Encoding.UTF8.GetBytes(injected);

            context.Response.Headers.Remove("Content-Encoding");
            context.Response.Headers.Remove("ETag");
            context.Response.Headers.CacheControl = "no-cache";
            context.Response.ContentLength = outBytes.Length;

            await originalBody.WriteAsync(outBytes, context.RequestAborted).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "WebClientInjectionMiddleware failed to transform {Path}; falling back.", context.Request.Path);
            if (!context.Response.HasStarted && buffer.Length > 0)
            {
                buffer.Position = 0;
                await buffer.CopyToAsync(originalBody, context.RequestAborted).ConfigureAwait(false);
            }
            else
            {
                throw;
            }
        }
        finally
        {
            context.Response.Body = originalBody;
        }
    }
}
