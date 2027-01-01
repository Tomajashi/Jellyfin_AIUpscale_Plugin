using System.Security.Claims;

namespace Jellyfin.Plugin.AIUpscale;

/// <summary>
/// Shared helper for extracting authenticated Jellyfin user IDs and admin status from claims principals.
/// </summary>
internal static class ClaimsIdentityHelper
{
    public static Guid ResolveAuthenticatedUserId(ClaimsPrincipal? principal)
    {
        if (principal?.Identity?.IsAuthenticated != true)
        {
            return Guid.Empty;
        }

        return ParseUserId(principal);
    }

    public static (Guid UserId, bool IsAdmin) ResolveCallerIdentity(ClaimsPrincipal? principal)
    {
        Guid userId = ParseUserId(principal);
        bool isAdmin = principal is not null &&
            (principal.IsInRole("Administrator")
             || string.Equals(principal.FindFirstValue("Jellyfin-IsAdministrator"), "true", StringComparison.OrdinalIgnoreCase));
        return (userId, isAdmin);
    }

    private static Guid ParseUserId(ClaimsPrincipal? principal)
    {
        if (principal is null)
        {
            return Guid.Empty;
        }

        string? rawId = principal.FindFirstValue("Jellyfin-UserId")
            ?? principal.FindFirstValue(ClaimTypes.NameIdentifier);
        return Guid.TryParse(rawId, out Guid userId) ? userId : Guid.Empty;
    }
}
