CREATE TABLE `analytics_daily` (
	`day` integer NOT NULL,
	`visitor` text NOT NULL,
	`flags` integer NOT NULL,
	PRIMARY KEY(`day`, `visitor`)
);
--> statement-breakpoint
CREATE TABLE `analytics_views` (
	`day` integer NOT NULL,
	`country` text NOT NULL,
	`views` integer NOT NULL,
	PRIMARY KEY(`day`, `country`)
);
