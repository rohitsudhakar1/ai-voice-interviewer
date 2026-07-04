"""CLI entrypoint for the AI Job Source Agent.

Default output is exactly one line:
    company name, career page URL, open position URL

Coverage notes (which step used heuristics vs LLM vs browser) go to stderr, so
stdout stays clean and pipeable. Use --json for a structured variant.

Examples:
    # Fixture company (offline first hop):
    job-source vanta

    # Untuned company, live — skip LinkedIn, crawl its site directly:
    job-source --website https://www.acme.com --company "Acme"

    # Structured output:
    job-source vanta --json
"""

from __future__ import annotations

import json
import logging
import sys
from urllib.parse import urlparse

import typer

from common.config import get_settings
from common.logging import configure_logging
from job_source.linkedin import Listing
from job_source.pipeline import JobSourceResult, resolve_listing, run_pipeline_sync

app = typer.Typer(add_completion=False, help="AI Job Source Agent.")


def _company_from_url(url: str) -> str:
    host = urlparse(url).hostname or url
    return host.removeprefix("www.").split(".")[0].capitalize()


@app.command()
def main(
    listing: str = typer.Argument(
        None,
        help="Listing reference: a fixture name (e.g. 'vanta') or, with --provider api, "
        "a LinkedIn job URL. Omit when using --website.",
    ),
    website: str = typer.Option(
        None,
        "--website",
        "-w",
        help="Company website URL. Bypasses the LinkedIn hop for an untuned live run.",
    ),
    company: str = typer.Option(
        None, "--company", "-c", help="Company name to pair with --website."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit structured JSON instead of the line."),
    details: bool = typer.Option(
        False, "--details", help="Show the scraped evidence (role title, # open roles, methods)."
    ),
    provider: str = typer.Option(
        None, "--provider", help="Override LinkedIn provider: fixture | api."
    ),
    no_llm: bool = typer.Option(
        False, "--no-llm", help="Disable the LLM fallback (heuristics only)."
    ),
    no_browser: bool = typer.Option(
        False, "--no-browser", help="Disable the Playwright fallback (static fetch only)."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show debug-level coverage logs."),
) -> None:
    configure_logging(logging.DEBUG if verbose else logging.INFO)

    settings = get_settings()
    if provider:
        settings = settings.model_copy(update={"linkedin_provider": provider})

    # Build the listing: inline (--website) for untuned live runs, else provider.
    if website:
        source = Listing(
            company_name=company or _company_from_url(website),
            company_website=website,
        )
    elif listing:
        try:
            source = resolve_listing(listing, settings)
        except (FileNotFoundError, RuntimeError) as exc:
            typer.secho(str(exc), fg=typer.colors.RED, err=True)
            raise typer.Exit(1) from exc
    else:
        typer.secho("Provide a listing reference or --website. See --help.", fg="red", err=True)
        raise typer.Exit(2)

    result = run_pipeline_sync(
        source,
        allow_llm=not no_llm,
        allow_browser=not no_browser,
        settings=settings,
    )

    if as_json:
        json.dump(result.as_dict(), sys.stdout, indent=2)
        sys.stdout.write("\n")
        return

    if details:
        _print_details(result)
    print(result.as_line())


def _print_details(res: JobSourceResult) -> None:
    """Human-readable proof of what was scraped, printed above the canonical line."""
    via_careers = f"  [via {res.careers_method}]" if res.careers_method else ""
    via_role = f"  [via {res.role_method}]" if res.role_method else ""
    fetched = "headless browser" if res.used_browser else "static HTTP"

    bar = "=" * 60
    typer.secho("\n" + bar, fg=typer.colors.CYAN)
    typer.secho("  SCRAPED RESULT", fg=typer.colors.CYAN, bold=True)
    typer.echo(f"  Company:        {res.company_name}")
    typer.echo(f"  Careers page:   {res.career_page_url or '(not found)'}{via_careers}")
    if res.open_roles_found:
        typer.echo(f"  Open roles:     {res.open_roles_found} detected on the page")
    if res.open_position_title:
        typer.secho(f"  Selected role:  {res.open_position_title}", fg=typer.colors.GREEN)
    typer.echo(f"  Position URL:   {res.open_position_url or '(not found)'}{via_role}")
    typer.echo(f"  Fetched with:   {fetched}")
    for note in res.notes:
        typer.secho(f"  note: {note}", fg=typer.colors.YELLOW)
    typer.secho(bar + "\n", fg=typer.colors.CYAN)


if __name__ == "__main__":
    app()
